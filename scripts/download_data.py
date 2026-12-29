#!/usr/bin/env python3
"""Download TinyStories text data (train slice or full validation split).

By default, streams a clean story-aligned slice (120 MB ~ 30M unique tokens,
~150k stories) from `TinyStoriesV2-GPT4-train.txt` without downloading the
entire ~2.2 GB file.

Usage:
    uv run python scripts/download_data.py                          # 120 MB train slice
    uv run python scripts/download_data.py --max-mb 200             # 200 MB train slice
    uv run python scripts/download_data.py --split valid            # full 22.5 MB valid split
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

URLS = {
    "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}
DEFAULT_OUTS = {
    "train": "data/raw/tinystories_train.txt",
    "valid": "data/raw/tinystories_valid.txt",
}
EOT_MARKER = b"<|endoftext|>"


def download(url: str, out: Path, *, max_mb: float = 0.0, force: bool = False) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cap_bytes = int(max_mb * 1_000_000) if max_mb > 0 else 0
    min_existing = int(cap_bytes * 0.95) if cap_bytes > 0 else 1_000_000
    if not force and out.exists() and out.stat().st_size >= min_existing:
        print(f"Already downloaded: {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = out.with_suffix(out.suffix + ".part")
    headers = {"User-Agent": "ikelly-data-script/0.2"}
    # Request a slightly padded HTTP byte range when capped so the server knows early.
    if cap_bytes > 0:
        headers["Range"] = f"bytes=0-{cap_bytes + 65536}"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        content_len = int(resp.headers.get("Content-Length") or 0)
        target_total = min(content_len, cap_bytes) if (content_len and cap_bytes) else (cap_bytes or content_len)
        done = 0
        last_report = -1
        tail_buf = b""

        with open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                tail_buf = (tail_buf + chunk)[-131072:]

                if target_total:
                    pct = min(100, int(done * 100 / target_total))
                    if pct >= last_report + 10:
                        last_report = pct
                        print(f"  {pct:3d}%  {done / 1e6:5.1f} / {target_total / 1e6:.1f} MB", flush=True)

                if cap_bytes > 0 and done >= cap_bytes:
                    # Read at most a couple extra chunks if needed to hit <|endoftext|> cleanly.
                    idx = tail_buf.rfind(EOT_MARKER)
                    if idx != -1:
                        trim_back = len(tail_buf) - (idx + len(EOT_MARKER))
                        # Keep one trailing newline if present.
                        after = tail_buf[idx + len(EOT_MARKER) :]
                        if after.startswith(b"\r\n"):
                            trim_back -= 2
                        elif after.startswith(b"\n"):
                            trim_back -= 1
                        if trim_back > 0:
                            fh.seek(done - trim_back)
                            fh.truncate()
                        break
                    if done >= cap_bytes + 65536:
                        break

    tmp.replace(out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "valid"], default="train")
    parser.add_argument("--out", default=None, help="Output path (default: data/raw/tinystories_<split>.txt)")
    parser.add_argument("--url", default=None, help="Override download URL")
    parser.add_argument(
        "--max-mb", type=float, default=None,
        help="Cap download size in MB, aligned to complete stories (default: 120 for train, 0=full for valid)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if output file already exists")
    args = parser.parse_args()

    url = args.url or URLS[args.split]
    out = Path(args.out or DEFAULT_OUTS[args.split])
    max_mb = (120.0 if args.split == "train" else 0.0) if args.max_mb is None else float(args.max_mb)
    try:
        download(url, out, max_mb=max_mb, force=args.force)
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print("You can also download the file manually and place it at:", out, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
