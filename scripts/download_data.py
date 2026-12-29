#!/usr/bin/env python3
"""Download TinyStories (validation split, ~22 MB of simple English stories).

TinyStories is a synthetic corpus of short stories using vocabulary a typical
3-4 year old understands. It is ideal for training tiny language models.

Usage:
    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --out data/raw/tinystories_valid.txt
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
DEFAULT_OUT = "data/raw/tinystories_valid.txt"


def download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 1_000_000:
        print(f"Already downloaded: {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = out.with_suffix(out.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kellylm-data-script/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_report = -1
        with open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = int(done * 100 / total)
                    if pct >= last_report + 10:
                        last_report = pct
                        print(f"  {pct:3d}%  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", flush=True)
    tmp.replace(out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    try:
        download(args.url, Path(args.out))
    except Exception as exc:  # network errors get a helpful message
        print(f"Download failed: {exc}", file=sys.stderr)
        print("You can also download the file manually and place it at:", args.out, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
