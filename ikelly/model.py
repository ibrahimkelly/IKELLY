"""The IKELLY transformer: a compact Llama-style decoder-only language model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (computed in float32 for stability)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x32.to(dtype) * self.weight


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine / sine tables for rotary position embeddings (half-split layout)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim / 2)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate pairs of features. x: (B, H, T, D), cos/sin: (T, D/2)."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


_NATIVE_GQA_OK: dict[str, bool] = {}


def _sdpa_with_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    n_rep: int,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Scaled dot-product attention using native PyTorch GQA when supported by the backend."""
    if n_rep <= 1:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, dropout_p=dropout_p
        )
    dev_key = q.device.type
    use_native = _NATIVE_GQA_OK.get(dev_key)
    if use_native is None:
        try:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, dropout_p=dropout_p, enable_gqa=True
            )
            _NATIVE_GQA_OK[dev_key] = True
            return out
        except (RuntimeError, TypeError, NotImplementedError):
            _NATIVE_GQA_OK[dev_key] = False
    elif use_native:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, dropout_p=dropout_p, enable_gqa=True
        )
    k_att = k.repeat_interleave(n_rep, dim=1)
    v_att = v.repeat_interleave(n_rep, dim=1)
    return F.scaled_dot_product_attention(
        q, k_att, v_att, attn_mask=attn_mask, is_causal=is_causal, dropout_p=dropout_p
    )


class Attention(nn.Module):
    """Multi-head causal self-attention with grouped-query attention (GQA) and KV cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present = (k, v) if use_cache else None

        dropout_p = self.dropout_p if self.training else 0.0
        if past_kv is not None and T > 1:
            # Chunked forward with a cache: query row j may attend up to past_len + j.
            total = past_len + T
            mask = torch.ones(T, total, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
            y = _sdpa_with_gqa(q, k, v, n_rep=self.n_rep, attn_mask=mask, dropout_p=dropout_p)
        else:
            causal = past_kv is None and T > 1
            y = _sdpa_with_gqa(q, k, v, n_rep=self.n_rep, is_causal=causal, dropout_p=dropout_p)

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(y), present


class SwiGLU(nn.Module):
    """Feed-forward network with gated SiLU activations."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-norm transformer block: attention + SwiGLU MLP with residual connections."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, present = self.attn(self.attn_norm(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, present


class IKELLY(nn.Module):
    """Decoder-only language model.

    forward(idx, past_kv=None, use_cache=False) -> (logits, present_kv)
      idx:      LongTensor (B, T) of token ids
      past_kv:  list of (k, v) tensors per layer from a previous call
      returns:  logits (B, T, vocab_size) and (if use_cache) the new KV cache
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

        # Scale residual output projections so deep residual streams start small.
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            block.attn.o_proj._resid_std = resid_std  # type: ignore[attr-defined]
            block.mlp.down_proj._resid_std = resid_std  # type: ignore[attr-defined]
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = float(getattr(module, "_resid_std", 0.02))
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        if idx.dim() != 2:
            raise ValueError(f"idx must be 2D (batch, seq), got shape {tuple(idx.shape)}")
        B, T = idx.shape
        past_len = 0 if past_kv is None else past_kv[0][0].size(2)
        if past_len + T > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + T} exceeds max_seq_len={self.config.max_seq_len}"
            )

        x = self.emb_dropout(self.tok_emb(idx))
        cos = self.cos_cache[past_len : past_len + T]
        sin = self.sin_cache[past_len : past_len + T]

        present: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv[i]
            x, layer_present = block(x, cos, sin, past_kv=layer_past, use_cache=use_cache)
            if present is not None:
                present.append(layer_present)  # type: ignore[arg-type]

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, present
