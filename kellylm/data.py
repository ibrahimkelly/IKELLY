"""Corpus tokenization, the binary token dataset, and batch sampling."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .tokenizer import BPETokenizer

META_NAME = "meta.json"


def tokenize_corpus(
    text_path: str | Path,
    tokenizer: BPETokenizer,
    out_dir: str | Path,
    *,
    val_fraction: float = 0.02,
    chunk_chars: int = 2_000_000,
    verbose: bool = True,
) -> dict:
    """Tokenize a UTF-8 text file into a flat binary token stream + meta.json.

    Text is encoded in newline-aligned chunks so we never split a special token
    or a multi-byte character, and so progress is visible on large corpora.
    """
    text_path = Path(text_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    text = text_path.read_text(encoding="utf-8", errors="replace")
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    tokens_path = out_dir / "tokens.bin"

    total = 0
    pieces: list[str] = []
    pos = 0
    n = len(text)

    def flush(pieces_list: list[str]) -> None:
        nonlocal total
        if not pieces_list:
            return
        ids = tokenizer.encode("".join(pieces_list))
        if ids:
            np.asarray(ids, dtype=dtype).tofile(fh)
            total += len(ids)
        pieces_list.clear()

    t0 = time.time()
    with open(tokens_path, "wb") as fh:
        buf_len = 0
        while pos < n:
            nl = text.find("\n", pos)
            end = n if nl == -1 else nl + 1
            pieces.append(text[pos:end])
            buf_len += end - pos
            pos = end
            if buf_len >= chunk_chars:
                flush(pieces)
                buf_len = 0
                if verbose:
                    print(
                        f"  tokenized {pos / 1e6:.1f}/{n / 1e6:.1f} MB -> {total:,} tokens "
                        f"[{time.time() - t0:.1f}s]",
                        flush=True,
                    )
        flush(pieces)

    meta = {
        "tokens_file": tokens_path.name,
        "dtype": "uint16" if dtype == np.uint16 else "uint32",
        "num_tokens": total,
        "val_fraction": val_fraction,
        "vocab_size": tokenizer.vocab_size,
        "source": str(text_path),
    }
    (out_dir / META_NAME).write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"  done: {total:,} tokens, {total / 8 / 1e6:.1f} MB binary [{time.time() - t0:.1f}s]")
    return meta


class TokenDataset:
    """Random access to fixed-length (input, target) windows of a token stream.

    Tokens are loaded lazily with np.memmap. The last `val_fraction` of the
    stream is held out for validation.
    """

    def __init__(self, data_dir: str | Path, block_size: int, split: str = "train") -> None:
        data_dir = Path(data_dir)
        self.data_dir = data_dir
        meta_path = data_dir / META_NAME
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No tokenized dataset found at {data_dir}. Run `kellylm tokenize ...` first."
            )
        self.meta = json.loads(meta_path.read_text())
        dtype_name = self.meta.get("dtype", "uint16")
        self.dtype = np.uint16 if dtype_name == "uint16" else np.uint32
        data = np.memmap(data_dir / self.meta["tokens_file"], dtype=self.dtype, mode="r")

        val_fraction = float(self.meta.get("val_fraction", 0.02))
        n = len(data)
        n_val = int(n * val_fraction)
        if split == "train":
            self.data = data[: n - n_val]
        elif split == "val":
            self.data = data[n - n_val :]
        else:
            raise ValueError("split must be 'train' or 'val'")

        self.block_size = block_size
        self.split = split
        if len(self.data) <= block_size + 1:
            raise ValueError(
                f"{split} split has only {len(self.data)} tokens, need > {block_size + 1}"
            )

    def __len__(self) -> int:
        return len(self.data) - self.block_size - 1

    def get_batch(
        self,
        batch_size: int,
        block_size: int | None = None,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_size = self.block_size if block_size is None else block_size
        if block_size > self.block_size:
            raise ValueError(f"block_size {block_size} exceeds dataset block_size {self.block_size}")
        max_start = len(self.data) - block_size - 1
        starts = torch.randint(0, max_start, (batch_size,), generator=generator).tolist()
        x = np.stack([self.data[i : i + block_size] for i in starts]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + block_size] for i in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
