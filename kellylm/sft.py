"""Supervised fine-tuning (chat / instruction tuning) for KellyLM."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .chat import generate_reply
from .chat_template import DEFAULT_SYSTEM_PROMPT, build_sft_example
from .checkpoint import load_checkpoint, resolve_device
from .tokenizer import BPETokenizer
from .train import build_optimizer, get_lr

SAMPLE_PROMPTS = [
    "Hello!",
    "What is your name?",
    "Tell me a story about a cat.",
]


@dataclass
class SFTConfig:
    base_checkpoint: str = "checkpoints/kellylm-micro/best.pt"
    data_path: str = "data/chat/chat.jsonl"
    out_dir: str = "checkpoints/kellylm-chat"

    epochs: float = 4.0
    batch_size: int = 16
    block_size: int = 384
    learning_rate: float = 4e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    val_fraction: float = 0.05
    eval_batch_size: int = 32
    log_interval: int = 5
    sample_tokens: int = 120

    seed: int = 1337
    device: str = "auto"


def load_chat_examples(
    path: str | Path, tokenizer: BPETokenizer, max_len: int
) -> list[tuple[list[int], list[int], str]]:
    """Load JSONL chat data into (input_ids, labels, source) triples."""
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
            # Short examples can be upsampled via an optional "repeat" field so
            # they get enough gradient signal next to long story examples.
            repeat = max(1, int(obj.get("repeat", 1))) if isinstance(obj, dict) else 1
            for _ in range(repeat):
                examples.append((ids, labels, source))
    if skipped:
        print(f"  skipped {skipped} examples with no usable assistant tokens")
    return examples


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


@torch.no_grad()
def evaluate_chat(
    model,
    examples: list[tuple[list[int], list[int], str]],
    batch_size: int,
    pad_id: int,
    device,
) -> float:
    was_training = model.training
    model.eval()
    total_loss, total_batches = 0.0, 0
    for i in range(0, len(examples), batch_size):
        x, y = collate(examples[i : i + batch_size], pad_id)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        total_loss += float(loss.item())
        total_batches += 1
    if was_training:
        model.train()
    return total_loss / max(1, total_batches)


def sft(cfg: SFTConfig) -> dict:
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, meta = load_checkpoint(cfg.base_checkpoint, device=device)
    pad_id = tokenizer.eot_id
    print(
        f"KellyLM SFT | base={cfg.base_checkpoint} | params={model.num_parameters():,} | "
        f"device={device} | max_len={cfg.block_size}\n",
        flush=True,
    )

    examples = load_chat_examples(cfg.data_path, tokenizer, max_len=cfg.block_size)
    if len(examples) < 10:
        raise ValueError(f"Need at least 10 chat examples, found {len(examples)}")
    rng = random.Random(cfg.seed)
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * cfg.val_fraction)) if len(examples) >= 20 else 0
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    steps_per_epoch = max(1, math.ceil(len(train_examples) / cfg.batch_size))
    total_steps = max(1, int(round(cfg.epochs * steps_per_epoch)))
    warmup_steps = max(1, int(cfg.warmup_ratio * total_steps))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    print(
        f"  examples: {len(train_examples)} train / {len(val_examples)} val | "
        f"epochs={cfg.epochs} | steps/epoch={steps_per_epoch} | total_steps={total_steps} | "
        f"lr={cfg.learning_rate:g}\n",
        flush=True,
    )

    optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay)
    best_val = float("inf")

    def _save(name: str, step: int, val_loss: float | None, best: bool = False) -> None:
        ckpt = {
            "format": "kellylm-v1",
            "model_config": model.config.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "tokenizer": tokenizer.to_dict(),
            "step": step,
            "val_loss": val_loss,
            "train_config": asdict(cfg),
            "extra": {
                "kind": "sft",
                "base_checkpoint": cfg.base_checkpoint,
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
        print(f"  --- samples @ step {step} (val_loss {val_loss:.4f}) ---", flush=True)
        for prompt in SAMPLE_PROMPTS:
            reply = generate_reply(
                model, tokenizer, [{"role": "user", "content": prompt}],
                temperature=0.7, top_p=0.95, max_new_tokens=cfg.sample_tokens,
                default_system=DEFAULT_SYSTEM_PROMPT, seed=cfg.seed + step,
            )
            print(f"  user: {prompt}\n  kellylm: {reply.replace(chr(10), ' ')}\n", flush=True)

    if val_examples:
        val_loss0 = evaluate_chat(model, val_examples, cfg.eval_batch_size, pad_id, device)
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
    last_val: float | None = None
    step = 0

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1, total_steps, cfg.learning_rate, warmup_steps, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = next(stream)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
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
                evaluate_chat(model, val_examples, cfg.eval_batch_size, pad_id, device)
                if val_examples else float(loss.item())
            )
            last_val = val_loss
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
