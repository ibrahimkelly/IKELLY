"""Supervised fine-tuning (chat / instruction tuning) for IKELLY."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from .chat import generate_reply
from .chat_template import DEFAULT_SYSTEM_PROMPT, build_sft_example
from .checkpoint import (
    autocast_context,
    find_default_checkpoint,
    load_checkpoint,
    resolve_amp_dtype,
    resolve_device,
)
from .model import IKELLY
from .tokenizer import BPETokenizer
from .train import build_optimizer, get_lr

SAMPLE_PROMPTS = [
    "Hello!",
    "What is your name?",
    "What is 14 + 5?",
    "Tell me a story about a cat.",
]


@dataclass
class SFTConfig:
    base_checkpoint: str | None = None
    data_path: str = "data/chat/chat.jsonl"
    out_dir: str = "checkpoints/ikelly-chat"

    epochs: float = 4.0
    batch_size: int = 16
    block_size: int = 512
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    val_fraction: float = 0.05
    eval_batch_size: int = 32
    log_interval: int = 10
    sample_tokens: int = 120

    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"


def _canonical_messages_key(messages: list[dict]) -> str:
    norm = [{"role": m.get("role", ""), "content": (m.get("content") or "").strip()} for m in messages]
    return json.dumps(norm, ensure_ascii=False, sort_keys=True)


def load_unique_chat_rows(path: str | Path) -> list[dict]:
    """Load JSONL chat rows and deduplicate identical conversations.

    If a legacy file contains duplicated rows without a `repeat` field, their
    multiplicity is folded into `repeat` so train/val splitting remains leak-free.
    """
    by_key: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            messages = obj["messages"] if isinstance(obj, dict) else obj
            source = obj.get("source", "") if isinstance(obj, dict) else ""
            rep = max(1, int(obj.get("repeat", 1))) if isinstance(obj, dict) else 1
            key = _canonical_messages_key(messages)
            if key in by_key:
                by_key[key]["repeat"] += rep
            else:
                by_key[key] = {"messages": messages, "source": source, "repeat": rep}
    return list(by_key.values())


def split_unique_chat_rows(
    rows: list[dict], *, val_fraction: float = 0.05, seed: int = 1337
) -> tuple[list[dict], list[dict]]:
    """Stratified deterministic split of unique chat rows into (train_rows, val_rows).

    Guarantees 0% exact-conversation overlap between train and validation sets.
    """
    # Ensure uniqueness even if caller passed raw un-deduplicated rows.
    deduped: dict[str, dict] = {}
    for r in rows:
        key = _canonical_messages_key(r["messages"])
        rep = max(1, int(r.get("repeat", 1)))
        if key in deduped:
            deduped[key]["repeat"] += rep
        else:
            deduped[key] = {"messages": r["messages"], "source": r.get("source", ""), "repeat": rep}
    unique = list(deduped.values())

    if len(unique) < 20 or val_fraction <= 0.0:
        return unique, []

    by_source: dict[str, list[dict]] = {}
    for r in unique:
        by_source.setdefault(r.get("source", ""), []).append(r)

    rng = random.Random(seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for src in sorted(by_source):
        group = list(by_source[src])
        rng.shuffle(group)
        n_g = len(group)
        if n_g >= 10:
            k_val = max(1, int(round(n_g * val_fraction)))
        else:
            k_val = int(round(n_g * val_fraction))
        k_val = min(k_val, n_g - 1) if n_g > 1 else 0
        val_rows.extend(group[:k_val])
        train_rows.extend(group[k_val:])

    if not val_rows and len(train_rows) >= 20:
        rng.shuffle(train_rows)
        val_rows.append(train_rows.pop(0))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def load_chat_examples(
    path: str | Path, tokenizer: BPETokenizer, max_len: int
) -> list[tuple[list[int], list[int], str]]:
    """Load JSONL chat data into (input_ids, labels, source) triples (expanding `repeat`)."""
    examples: list[tuple[list[int], list[int], str]] = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            messages = obj["messages"] if isinstance(obj, dict) else obj
            source = obj.get("source", "") if isinstance(obj, dict) else ""
            ids, labels = build_sft_example(messages, tokenizer, max_len=max_len)
            if len(ids) < 2 or not any(l != -100 for l in labels):
                skipped += 1
                continue
            repeat = max(1, int(obj.get("repeat", 1))) if isinstance(obj, dict) else 1
            for _ in range(repeat):
                examples.append((ids, labels, source))
    if skipped:
        print(f"  skipped {skipped} examples with no usable assistant tokens")
    return examples


def load_and_split_chat_examples(
    path: str | Path,
    tokenizer: BPETokenizer,
    max_len: int,
    *,
    val_fraction: float = 0.05,
    seed: int = 1337,
) -> tuple[list[tuple[list[int], list[int], str]], list[tuple[list[int], list[int], str]], int]:
    """Load unique rows, filter invalid ones, split into train/val, and upsample train only."""
    unique_rows = load_unique_chat_rows(path)
    usable_rows: list[dict] = []
    skipped = 0
    for r in unique_rows:
        ids, labels = build_sft_example(r["messages"], tokenizer, max_len=max_len)
        if len(ids) < 2 or not any(l != -100 for l in labels):
            skipped += 1
            continue
        usable_rows.append({**r, "_ids": ids, "_labels": labels})
    if skipped:
        print(f"  skipped {skipped} examples with no usable assistant tokens")

    train_rows, val_rows = split_unique_chat_rows(usable_rows, val_fraction=val_fraction, seed=seed)
    # Re-attach encoded ids/labels via canonical key lookup so we don't encode twice.
    encoded_map = {_canonical_messages_key(r["messages"]): (r["_ids"], r["_labels"]) for r in usable_rows}

    train_examples: list[tuple[list[int], list[int], str]] = []
    for r in train_rows:
        ids, labels = encoded_map[_canonical_messages_key(r["messages"])]
        for _ in range(max(1, int(r.get("repeat", 1)))):
            train_examples.append((ids, labels, r.get("source", "")))

    val_examples: list[tuple[list[int], list[int], str]] = []
    for r in val_rows:
        ids, labels = encoded_map[_canonical_messages_key(r["messages"])]
        val_examples.append((ids, labels, r.get("source", "")))

    return train_examples, val_examples, len(usable_rows)


def reinit_collapsed_special_tokens(
    model: IKELLY, tokenizer: BPETokenizer, *, seed: int = 1337
) -> list[str]:
    """Re-initialize chat role tokens if pretraining collapsed them via tied LM-head gradients.

    During pretraining with tied weights and no chat markup in the corpus, unused
    special tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) receive only repulsive
    output-head gradients, driving them into a ~0.9998-collinear cone. Resetting them
    to `mean(regular_emb) + N(0, std^2)` makes role boundaries immediately distinct.
    """
    role_tokens = [t for t in ("<|system|>", "<|user|>", "<|assistant|>") if t in tokenizer._special_to_id]
    if len(role_tokens) < 2:
        return []
    role_ids = [tokenizer.token_to_id(t) for t in role_tokens]

    with torch.no_grad():
        W = model.tok_emb.weight
        vecs = F.normalize(W[role_ids].float(), dim=-1)
        sim = vecs @ vecs.T
        n = len(role_ids)
        mean_cos = float(((sim.sum() - n) / (n * (n - 1))).item())
        if mean_cos < 0.85:
            return []

        n_regular = max(1, tokenizer.vocab_size - len(tokenizer.special_tokens))
        reg = W[:n_regular].float()
        mu = reg.mean(dim=0)
        sigma = float(reg.std().item())
        gen = torch.Generator().manual_seed(seed + 991)
        noise = torch.randn((n, W.size(1)), generator=gen, dtype=torch.float32) * sigma
        fresh = (mu.unsqueeze(0) + noise.to(mu.device)).to(dtype=W.dtype)
        for idx_pos, tid in enumerate(role_ids):
            W[tid].copy_(fresh[idx_pos])
    return role_tokens


def collate(
    batch: list[tuple[list[int], list[int], str]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch. Returns x, y where y holds next-token labels (-100 = masked)."""
    max_len = max(len(ids) for ids, _, _ in batch)
    b = len(batch)
    x = torch.full((b, max_len - 1), pad_id, dtype=torch.long)
    y = torch.full((b, max_len - 1), -100, dtype=torch.long)
    for i, (ids, labels, _) in enumerate(batch):
        n = len(ids)
        x[i, : n - 1] = torch.tensor(ids[:-1], dtype=torch.long)
        y[i, : n - 1] = torch.tensor(labels[1:], dtype=torch.long)
    return x, y


def masked_example_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Per-example mean cross-entropy (prevents 150-token stories from drowning out 6-token answers).

    Returns `(mean_loss_over_valid_examples, num_valid_examples)`.
    """
    bsz, seq_len, vocab = logits.shape
    tok_loss = F.cross_entropy(
        logits.float().reshape(bsz * seq_len, vocab),
        targets.reshape(bsz * seq_len),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len)
    mask = (targets != -100).float()
    counts = mask.sum(dim=1)
    valid = counts > 0
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return tok_loss.sum() * 0.0, 0
    per_ex = tok_loss[valid].sum(dim=1) / counts[valid]
    return per_ex.mean(), n_valid


@torch.no_grad()
def evaluate_chat(
    model: IKELLY,
    examples: list[tuple[list[int], list[int], str]],
    batch_size: int,
    pad_id: int,
    device: str | torch.device,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    """Compute mean per-example cross-entropy loss across `examples`."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_examples = 0
    for i in range(0, len(examples), batch_size):
        x, y = collate(examples[i : i + batch_size], pad_id)
        x, y = x.to(device), y.to(device)
        with autocast_context(device, amp_dtype):
            logits, _ = model(x)
            batch_mean, n_valid = masked_example_loss(logits, y)
        if n_valid == 0:
            continue
        total_loss += float(batch_mean.item()) * n_valid
        total_examples += n_valid
    if was_training:
        model.train()
    return total_loss / max(1, total_examples)


def sft(cfg: SFTConfig) -> dict:
    device = resolve_device(cfg.device)
    amp_dtype = resolve_amp_dtype(device, cfg.dtype)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt = cfg.base_checkpoint or find_default_checkpoint("checkpoints", prefer_chat=False)
    if not base_ckpt:
        raise FileNotFoundError("No base checkpoint found for SFT. Train a base model first.")
    model, tokenizer, meta = load_checkpoint(base_ckpt, device=device)
    block_size = min(int(cfg.block_size), model.config.max_seq_len)
    cfg = replace(cfg, base_checkpoint=base_ckpt, block_size=block_size)

    pad_id = tokenizer.eot_id
    dtype_label = str(amp_dtype).replace("torch.", "")
    print(
        f"IKELLY SFT | base={base_ckpt} | params={model.num_parameters():,} | "
        f"device={device} ({dtype_label}) | max_len={block_size}\n",
        flush=True,
    )

    reset_toks = reinit_collapsed_special_tokens(model, tokenizer, seed=cfg.seed)
    if reset_toks:
        print(f"  re-initialized collapsed role embeddings: {', '.join(reset_toks)}", flush=True)

    train_examples, val_examples, n_unique = load_and_split_chat_examples(
        cfg.data_path, tokenizer, max_len=block_size, val_fraction=cfg.val_fraction, seed=cfg.seed
    )
    if n_unique < 10:
        raise ValueError(f"Need at least 10 unique chat examples, found {n_unique}")

    steps_per_epoch = max(1, math.ceil(len(train_examples) / cfg.batch_size))
    total_steps = max(1, int(round(cfg.epochs * steps_per_epoch)))
    warmup_steps = max(1, int(cfg.warmup_ratio * total_steps))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    print(
        f"  examples: {n_unique} unique -> {len(train_examples)} upsampled train / "
        f"{len(val_examples)} held-out unique val (0% overlap)\n"
        f"  epochs={cfg.epochs} | steps/epoch={steps_per_epoch} | total_steps={total_steps} | "
        f"lr={cfg.learning_rate:g}\n",
        flush=True,
    )

    optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay)
    use_scaler = torch.device(device).type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    best_val = float("inf")

    def _save(name: str, step: int, val_loss: float | None, best: bool = False) -> None:
        ckpt = {
            "format": "ikelly-v1",
            "model_config": model.config.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "tokenizer": tokenizer.to_dict(),
            "step": step,
            "val_loss": val_loss,
            "train_config": asdict(cfg),
            "extra": {
                "kind": "sft",
                "base_checkpoint": base_ckpt,
                "is_best": best,
                "chat": True,
            },
        }
        tmp = out_dir / (name + ".tmp")
        torch.save(ckpt, tmp)
        tmp.replace(out_dir / name)

    def _show_samples(val_loss: float | None, step: int) -> None:
        if cfg.sample_tokens <= 0:
            return
        v_str = f"{val_loss:.4f}" if val_loss is not None else "n/a"
        print(f"  --- samples @ step {step} (val_loss {v_str}) ---", flush=True)
        for prompt in SAMPLE_PROMPTS:
            reply = generate_reply(
                model, tokenizer, [{"role": "user", "content": prompt}],
                temperature=0.7, top_p=0.95, max_new_tokens=cfg.sample_tokens,
                default_system=DEFAULT_SYSTEM_PROMPT, seed=cfg.seed + step,
            )
            print(f"  user: {prompt}\n  ikelly: {reply.replace(chr(10), ' ')}\n", flush=True)

    if val_examples:
        val_loss0 = evaluate_chat(model, val_examples, cfg.eval_batch_size, pad_id, device, amp_dtype=amp_dtype)
        print(f"  initial val_loss {val_loss0:.4f} (ppl {math.exp(min(val_loss0, 20)):.2f})", flush=True)
        _show_samples(val_loss0, 0)

    def _batch_stream():
        local_rng = random.Random(cfg.seed + 100)
        while True:
            perm = list(range(len(train_examples)))
            local_rng.shuffle(perm)
            for i in range(0, len(perm), cfg.batch_size):
                idxs = perm[i : i + cfg.batch_size]
                yield collate([train_examples[j] for j in idxs], pad_id)

    stream = _batch_stream()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    t_log = t0
    running_loss, log_count = 0.0, 0
    step = 0

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1, total_steps, cfg.learning_rate, warmup_steps, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = next(stream)
        x, y = x.to(device), y.to(device)
        with autocast_context(device, amp_dtype):
            logits, _ = model(x)
            loss, _ = masked_example_loss(logits, y)
        if use_scaler:
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += float(loss.item())
        log_count += 1

        if step % cfg.log_interval == 0 or step == 1:
            now = time.time()
            avg = running_loss / max(1, log_count)
            print(
                f"step {step:4d}/{total_steps} | loss {avg:.4f} | lr {lr:.2e} | "
                f"{(now - t_log) / max(1, log_count):.2f}s/step | elapsed {now - t0:.1f}s",
                flush=True,
            )
            running_loss, log_count, t_log = 0.0, 0, now

        epoch_done = step % steps_per_epoch == 0 or step == total_steps
        if epoch_done:
            val_loss = (
                evaluate_chat(model, val_examples, cfg.eval_batch_size, pad_id, device, amp_dtype=amp_dtype)
                if val_examples else float(loss.item())
            )
            print(
                f"  epoch {step / steps_per_epoch:.2f} done @ step {step}: val_loss {val_loss:.4f} "
                f"(ppl {math.exp(min(val_loss, 20)):.2f})",
                flush=True,
            )
            if val_loss < best_val:
                best_val = val_loss
                _save("best.pt", step, val_loss, best=True)
                print(f"  new best chat checkpoint saved (val_loss {best_val:.4f})", flush=True)
            _save("last.pt", step, val_loss)
            _show_samples(val_loss, step)
            model.train()

    print(
        f"SFT done. steps={step} best_val={best_val:.4f} time={time.time() - t0:.1f}s -> {out_dir}",
        flush=True,
    )
    return {"best_val": best_val, "steps": step}
