"""Autoregressive sampling for IKELLY: temperature, top-k, top-p, repetition penalty."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable

import torch

from .model import IKELLY


def _repetition_penalty(logits: torch.Tensor, prev_ids: list[int], penalty: float) -> torch.Tensor:
    """Keskar-style repetition penalty applied to the 1D logits of one batch row."""
    if penalty == 1.0 or not prev_ids:
        return logits
    ids = torch.tensor(sorted(set(prev_ids)), dtype=torch.long, device=logits.device)
    ids = ids[(ids >= 0) & (ids < logits.numel())]
    vals = logits[ids]
    vals = torch.where(vals > 0, vals / penalty, vals * penalty)
    out = logits.clone()
    out[ids] = vals
    return out


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.numel():
        return logits
    threshold = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    # Keep the smallest set of top tokens whose cumulative mass reaches p.
    remove = (cum - probs) > p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, sorted_idx, sorted_logits)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token id from a 1D logits vector."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits.float() / temperature
    if top_k:
        logits = _top_k_filter(logits, int(top_k))
    if top_p is not None and top_p < 1.0:
        logits = _top_p_filter(logits, float(top_p))
    probs = torch.softmax(logits, dim=-1)
    if generator is not None:
        # torch.Generator is CPU-bound; sampling on CPU keeps MPS/CUDA portable.
        return int(torch.multinomial(probs.cpu(), 1, generator=generator).item())
    return int(torch.multinomial(probs, 1).item())


@torch.no_grad()
def generate(
    model: IKELLY,
    idx: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
    stop_ids: Iterable[int] | None = None,
    seed: int | None = None,
    callback: Callable[[int, int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> torch.Tensor:
    """Generate tokens after `idx` (LongTensor of shape (B, T)) using the KV cache.

    Stops early once every batch row has produced a token in `stop_ids` (or eos_id),
    or when `stop_event` is set. Already-finished batch rows do not consume further
    RNG draws.
    """
    if max_new_tokens <= 0:
        return idx
    model.eval()
    device = idx.device
    max_seq_len = model.config.max_seq_len

    full_idx = idx
    prompt_len = idx.size(1)
    ctx_idx = idx[:, -max_seq_len:].contiguous() if idx.size(1) > max_seq_len else idx

    stop: set[int] = set()
    if eos_id is not None:
        stop.add(int(eos_id))
    if stop_ids is not None:
        stop.update(int(s) for s in stop_ids)
    pad_tok = min(stop) if stop else 0

    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    batch = full_idx.size(0)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)

    logits, cache = model(ctx_idx, use_cache=True)
    next_logits = logits[:, -1, :]
    ctx_len = ctx_idx.size(1)
    slide_keep = max(1, max_seq_len - max(1, max_seq_len // 4))

    for step in range(max_new_tokens):
        if stop_event is not None and stop_event.is_set():
            break

        next_ids: list[int] = []
        for b in range(batch):
            if bool(finished[b]):
                next_ids.append(pad_tok)
                continue
            row = next_logits[b].float()
            if repetition_penalty != 1.0:
                recent = full_idx[b, prompt_len:].tolist()
                row = _repetition_penalty(row, recent, repetition_penalty)
            tok = sample_next_token(
                row, temperature=temperature, top_k=top_k, top_p=top_p, generator=gen
            )
            next_ids.append(tok)
            if callback is not None:
                callback(tok, b)

        next_tensor = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
        full_idx = torch.cat((full_idx, next_tensor), dim=1)
        ctx_len += 1

        if stop:
            stop_mask = torch.tensor([t in stop for t in next_ids], dtype=torch.bool, device=device)
            finished = finished | stop_mask
            if bool(finished.all()):
                break
        if step == max_new_tokens - 1:
            break
        if stop_event is not None and stop_event.is_set():
            break

        if ctx_len >= max_seq_len:
            # Context window is full: drop a 1/4 chunk of oldest tokens so we don't rebuild every step.
            ctx_idx = full_idx[:, -slide_keep:].contiguous()
            logits, cache = model(ctx_idx, use_cache=True)
            next_logits = logits[:, -1, :]
            ctx_len = ctx_idx.size(1)
        else:
            logits, cache = model(next_tensor, past_kv=cache, use_cache=True)
            next_logits = logits[:, -1, :]

    return full_idx


@torch.no_grad()
def generate_text(
    model: IKELLY,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    *,
    stop_ids: Iterable[int] | None = None,
    stop_strings: Iterable[str] | None = None,
    **kwargs,
) -> str:
    """Convenience wrapper: encode a prompt, sample a continuation, decode it."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.eot_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_len = idx.size(1)
    out = generate(model, idx, max_new_tokens, stop_ids=stop_ids, **kwargs)[0].tolist()
    gen_ids = out[prompt_len:]

    stops = set(int(s) for s in (stop_ids or ()))
    kept: list[int] = []
    for tok in gen_ids:
        if tok in stops or (tokenizer.eot_id is not None and tok == tokenizer.eot_id):
            break
        kept.append(tok)
    text = tokenizer.decode(kept)
    for s in stop_strings or ():
        if s in text:
            text = text.split(s)[0]
    return text
