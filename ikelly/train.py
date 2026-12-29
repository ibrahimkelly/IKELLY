"""Pretraining loop for IKELLY (next-token prediction on a tokenized corpus)."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import autocast_context, resolve_amp_dtype, resolve_device
from .config import DEFAULT_PRESET, ModelConfig
from .data import TokenDataset
from .generate import generate_text
from .model import IKELLY
from .tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    preset: str = DEFAULT_PRESET
    data_dir: str = "data/processed"
    tokenizer_path: str = "data/tokenizer.json"
    out_dir: str | None = None

    batch_size: int = 32
    block_size: int | None = None  # defaults to model_cfg.max_seq_len
    grad_accum_steps: int = 1
    # Either max_steps, or epochs (fractional epochs allowed) to derive max_steps.
    max_steps: int | None = None
    epochs: float | None = 1.2

    learning_rate: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.04
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dropout: float = 0.0

    eval_interval: int = 100
    eval_batches: int = 20
    save_interval: int = 250
    log_interval: int = 10
    sample_prompt: str = "Once upon a time"
    sample_tokens: int = 80

    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"
    resume: str | None = None


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    """Linear warmup followed by cosine decay. `step` is 0-based."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(
    model: IKELLY,
    dataset: TokenDataset,
    batch_size: int,
    block_size: int,
    device: str | torch.device,
    eval_batches: int,
    seed: int = 1234,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, block_size, device, generator=gen)
        with autocast_context(device, amp_dtype):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def build_optimizer(
    model: IKELLY,
    learning_rate: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
) -> torch.optim.AdamW:
    """AdamW with weight decay only on 2D+ weights (not norms, biases or embeddings)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "tok_emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=(beta1, beta2), eps=1e-8)


def train(cfg: TrainConfig) -> dict:
    device = resolve_device(cfg.device)
    amp_dtype = resolve_amp_dtype(device, cfg.dtype)
    torch.manual_seed(cfg.seed)

    tokenizer = BPETokenizer.load(cfg.tokenizer_path)
    model_cfg = ModelConfig.from_preset(cfg.preset, vocab_size=tokenizer.vocab_size, dropout=cfg.dropout)
    if tokenizer.vocab_size > model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size {tokenizer.vocab_size} exceeds model vocab_size {model_cfg.vocab_size}"
        )

    block_size = model_cfg.max_seq_len if cfg.block_size is None else int(cfg.block_size)
    if block_size > model_cfg.max_seq_len:
        raise ValueError(
            f"block_size ({block_size}) cannot exceed model max_seq_len ({model_cfg.max_seq_len})"
        )
    out_dir_str = cfg.out_dir or f"checkpoints/ikelly-{cfg.preset}"
    cfg = replace(cfg, block_size=block_size, out_dir=out_dir_str)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = IKELLY(model_cfg).to(device)

    train_ds = TokenDataset(cfg.data_dir, block_size, split="train")
    val_ds = TokenDataset(cfg.data_dir, block_size, split="val")

    tokens_per_step = cfg.batch_size * block_size * cfg.grad_accum_steps
    if cfg.max_steps is None:
        epochs = 1.2 if cfg.epochs is None else cfg.epochs
        max_steps = max(1, int(epochs * len(train_ds.data) / tokens_per_step))
    else:
        max_steps = int(cfg.max_steps)
    warmup_steps = max(1, int(cfg.warmup_ratio * max_steps))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio

    optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay, cfg.beta1, cfg.beta2)
    use_scaler = torch.device(device).type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val = float("inf")
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step") or 0)
        best_val = float(ckpt.get("val_loss") or float("inf"))
        print(f"Resumed from {cfg.resume} at step {start_step}")

    dtype_label = str(amp_dtype).replace("torch.", "")
    print(
        f"IKELLY pretraining | preset={cfg.preset} | params={model.num_parameters():,} "
        f"(non-embedding {model.num_parameters(non_embedding=True):,})\n"
        f"  device={device} ({dtype_label}) | vocab={model_cfg.vocab_size} | context={block_size} | "
        f"batch={cfg.batch_size}x{block_size} x accum {cfg.grad_accum_steps} "
        f"= {tokens_per_step:,} tokens/step\n"
        f"  train tokens={len(train_ds.data):,} | val tokens={len(val_ds.data):,} | "
        f"max_steps={max_steps} | lr={cfg.learning_rate:g} | warmup={warmup_steps} | out={out_dir}\n",
        flush=True,
    )

    def _save(name: str, step: int, val_loss: float | None, best: bool = False, with_optimizer: bool = False) -> None:
        ckpt = {
            "format": "ikelly-v1",
            "model_config": model.config.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "tokenizer": tokenizer.to_dict(),
            "step": step,
            "val_loss": val_loss,
            "train_config": asdict(cfg),
            "extra": {"kind": "pretrain", "preset": cfg.preset, "tokens_seen": step_tokens, "is_best": best},
        }
        if with_optimizer:  # only needed for resuming from last.pt
            ckpt["optimizer_state"] = optimizer.state_dict()
        tmp = out_dir / (name + ".tmp")
        torch.save(ckpt, tmp)
        tmp.replace(out_dir / name)

    step_tokens = start_step * tokens_per_step
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    t_log = t_start
    running_loss = 0.0
    log_count = 0
    last_val: float | None = None

    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, cfg.learning_rate, warmup_steps, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            x, y = train_ds.get_batch(cfg.batch_size, block_size, device)
            with autocast_context(device, amp_dtype):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
                scaled_loss = loss / cfg.grad_accum_steps
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += loss.item() / cfg.grad_accum_steps

        if use_scaler:
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        running_loss += step_loss
        log_count += 1
        step_tokens += tokens_per_step

        if (step + 1) % cfg.log_interval == 0 or step == start_step:
            now = time.time()
            dt = max(1e-6, now - t_log)
            tps = log_count * tokens_per_step / dt
            train_loss = running_loss / max(1, log_count)
            elapsed = now - t_start
            done = step + 1 - start_step
            eta = elapsed / done * (max_steps - step - 1)
            print(
                f"step {step + 1:5d}/{max_steps} | loss {train_loss:.4f} | lr {lr:.2e} | "
                f"{tps:,.0f} tok/s | elapsed {elapsed:6.1f}s | eta {eta:6.1f}s",
                flush=True,
            )
            running_loss = 0.0
            log_count = 0
            t_log = now

        is_last = step == max_steps - 1
        do_eval = (step + 1) % cfg.eval_interval == 0 or is_last
        if do_eval:
            val_loss = estimate_loss(
                model, val_ds, cfg.batch_size, block_size, device, cfg.eval_batches,
                seed=cfg.seed, amp_dtype=amp_dtype,
            )
            last_val = val_loss
            msg = f"  eval @ step {step + 1}: val_loss {val_loss:.4f} (ppl {math.exp(min(val_loss, 20)):.2f})"
            if cfg.sample_tokens > 0:
                sample = generate_text(
                    model, tokenizer, cfg.sample_prompt, max_new_tokens=cfg.sample_tokens,
                    temperature=0.8, top_p=0.95, repetition_penalty=1.1, seed=cfg.seed + step,
                )
                msg += "\n  sample: " + sample.replace("\n", " \\n ")
            print(msg, flush=True)
            if val_loss < best_val:
                best_val = val_loss
                _save("best.pt", step + 1, val_loss, best=True)
                print(f"  new best checkpoint saved (val_loss {best_val:.4f})", flush=True)
            model.train()

        if (step + 1) % cfg.save_interval == 0 or is_last:
            _save("last.pt", step + 1, last_val, with_optimizer=True)

    if not (out_dir / "last.pt").exists():
        _save("last.pt", max_steps, last_val, with_optimizer=True)
    total_time = time.time() - t_start
    print(
        f"Done. steps={max_steps - start_step} tokens_seen={step_tokens:,} "
        f"best_val={best_val:.4f} time={total_time:.1f}s -> {out_dir}",
        flush=True,
    )
    return {"best_val": best_val, "steps": max_steps, "tokens_seen": step_tokens, "time": total_time}
