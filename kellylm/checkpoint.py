"""Checkpoint helpers: save/load self-contained KellyLM checkpoints.

A checkpoint stores the model weights, the model config, the tokenizer and
training metadata, so a single `.pt` file is all you need to run a model.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

from .config import ModelConfig
from .model import KellyLM
from .tokenizer import BPETokenizer

CHECKPOINT_FORMAT = "kellylm-v1"


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def save_checkpoint(
    path: str | Path,
    model: KellyLM,
    tokenizer: BPETokenizer,
    *,
    step: int | None = None,
    val_loss: float | None = None,
    train_config: dict | None = None,
    extra: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "format": CHECKPOINT_FORMAT,
        "model_config": model.config.to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "tokenizer": tokenizer.to_dict(),
        "step": step,
        "val_loss": val_loss,
        "train_config": train_config,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str | Path, device: str = "auto"
) -> tuple[KellyLM, BPETokenizer, dict]:
    """Load a checkpoint. Returns (model in eval mode, tokenizer, metadata)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device = resolve_device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a KellyLM checkpoint (format={ckpt.get('format')!r})")
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = KellyLM(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
    meta = {
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "train_config": ckpt.get("train_config"),
        "extra": ckpt.get("extra") or {},
    }
    return model, tokenizer, meta


def find_default_checkpoint(root: str | Path = "checkpoints") -> str | None:
    """Prefer the chat model, then any trained model's best checkpoint."""
    root = Path(root)
    preferred = root / "kellylm-chat" / "best.pt"
    if preferred.exists():
        return str(preferred)
    candidates = sorted(glob.glob(str(root / "kellylm-*" / "best.pt")))
    if candidates:
        return candidates[-1]
    return None
