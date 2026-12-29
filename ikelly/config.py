"""Model configuration and size presets for IKELLY."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class ModelConfig:
    """Architecture hyper-parameters (a Llama-style decoder-only transformer)."""

    vocab_size: int = 4096
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 4
    d_model: int = 256
    d_ff: int = 704
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "ModelConfig":
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
        cfg = cls(**PRESETS[preset])
        for key, value in overrides.items():
            if value is not None:
                if not hasattr(cfg, key):
                    raise AttributeError(f"Unknown ModelConfig field: {key}")
                setattr(cfg, key, value)
        cfg.__post_init__()
        return cfg


# Presets roughly follow the GPT-2 / Llama design ratios (4 * d_model attention,
# ~2.7 * d_model SwiGLU feed-forward). Vocab size assumes the default 4096-token
# byte-level BPE tokenizer (3836 merges + 4 special tokens).
PRESETS: dict[str, dict[str, Any]] = {
    "nano": dict(vocab_size=4096, n_layers=4, n_heads=4, n_kv_heads=2, d_model=128, d_ff=384, max_seq_len=256),
    "micro": dict(vocab_size=4096, n_layers=6, n_heads=4, n_kv_heads=4, d_model=256, d_ff=704, max_seq_len=512),
    "small": dict(vocab_size=4096, n_layers=8, n_heads=6, n_kv_heads=2, d_model=384, d_ff=1024, max_seq_len=512),
    "base": dict(vocab_size=4096, n_layers=12, n_heads=6, n_kv_heads=2, d_model=384, d_ff=1280, max_seq_len=512),
    "medium": dict(vocab_size=4096, n_layers=12, n_heads=8, n_kv_heads=4, d_model=512, d_ff=1408, max_seq_len=1024),
}

DEFAULT_PRESET = "base"
