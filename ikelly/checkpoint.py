"""Checkpoint helpers: save/load self-contained IKELLY checkpoints.

A checkpoint stores the model weights, the model config, the tokenizer and
training metadata, so a single `.pt` file is all you need to run a model.
"""

from __future__ import annotations

import contextlib
import glob
import os
from pathlib import Path

import torch

from .config import ModelConfig
from .model import IKELLY
from .tokenizer import BPETokenizer

CHECKPOINT_FORMAT = "ikelly-v1"


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_amp_dtype(device: str | torch.device, dtype: str = "auto") -> torch.dtype:
    """Resolve mixed-precision autocast dtype for `device`."""
    dev_type = torch.device(device).type
    if dtype == "float32":
        return torch.float32
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float16":
        return torch.float16
    if dtype != "auto":
        raise ValueError(f"Unknown dtype {dtype!r}; choose auto, bfloat16, float16, or float32")
    if dev_type == "mps":
        return torch.bfloat16
    if dev_type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def autocast_context(device: str | torch.device, amp_dtype: torch.dtype):
    """Return a `torch.autocast` context manager when mixed precision is active."""
    dev_type = torch.device(device).type
    if amp_dtype == torch.float32 or dev_type not in ("cuda", "mps", "cpu"):
        return contextlib.nullcontext()
    return torch.autocast(device_type=dev_type, dtype=amp_dtype)


def model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def save_checkpoint(
    path: str | Path,
    model: IKELLY,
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
) -> tuple[IKELLY, BPETokenizer, dict]:
    """Load a checkpoint. Returns (model in eval mode, tokenizer, metadata)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device = resolve_device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a IKELLY checkpoint (format={ckpt.get('format')!r})")
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = IKELLY(cfg)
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


def find_default_checkpoint(
    root: str | Path = "checkpoints", *, prefer_chat: bool = True
) -> str | None:
    """Locate the default checkpoint (`prefer_chat=False` prefers base pretrained models)."""
    root = Path(root)
    chat_ckpt = root / "ikelly-chat" / "best.pt"
    base_ckpt = root / "ikelly-base" / "best.pt"
    if prefer_chat and chat_ckpt.exists():
        return str(chat_ckpt)
    if base_ckpt.exists():
        return str(base_ckpt)
    candidates = sorted(
        p for p in glob.glob(str(root / "ikelly-*" / "best.pt"))
        if Path(p) != chat_ckpt
    )
    if candidates:
        return candidates[-1]
    if chat_ckpt.exists():
        return str(chat_ckpt)
    return None
