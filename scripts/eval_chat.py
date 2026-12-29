#!/usr/bin/env python3
"""Quick accuracy check for a chat-tuned KellyLM checkpoint.

By default this evaluates on the same held-out 5% split that ``kellylm sft``
uses (rows are shuffled with seed 1337 and the first 5% are held out), so the
numbers are honest for the synthetic chat set rather than memorised rows.
Use ``--split all`` to score the full dataset.

For each example the model gets the system prompt, any conversation history,
and the user turn, then generates a reply. A reply counts as correct if the
reference answer appears in it (case-insensitive substring match); exact match
is reported too (useful for short answers like arithmetic). Stories use
generous max_new_tokens and are not expected to be reproduced verbatim.

Usage:
    uv run python scripts/eval_chat.py
    uv run python scripts/eval_chat.py --checkpoint checkpoints/kellylm-chat/best.pt --split all
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kellylm.chat import generate_reply  # noqa: E402
from kellylm.checkpoint import load_checkpoint  # noqa: E402

# Must match SFTConfig defaults so the split is the one SFT actually held out.
SFT_SEED = 1337
VAL_FRACTION = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--checkpoint", default="checkpoints/kellylm-chat/best.pt")
    parser.add_argument("--data", default="data/chat/chat.jsonl")
    parser.add_argument("--split", choices=["val", "all"], default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0, help="cap examples per source (0 = no cap)")
    parser.add_argument("--show-failures", type=int, default=3, help="print up to N failures per source")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.split == "val":
        rng = random.Random(SFT_SEED)
        rng.shuffle(rows)
        n_val = max(1, int(len(rows) * VAL_FRACTION)) if len(rows) >= 20 else 0
        rows = rows[:n_val]
    if args.limit > 0:
        by_src: dict[str, list[dict]] = {}
        for row in rows:
            by_src.setdefault(row.get("source", ""), []).append(row)
        rows = [r for pool in by_src.values() for r in pool[: args.limit]]

    model, tokenizer, meta = load_checkpoint(args.checkpoint, device=args.device)
    print(
        f"Checkpoint: {args.checkpoint} (step {meta.get('step')}, kind {(meta.get('extra') or {}).get('kind')})\n"
        f"Split: {args.split} ({len(rows)} examples)"
    )

    stats: dict[str, dict[str, int]] = {}
    failures: dict[str, list[str]] = {}
    for row in rows:
        messages = row["messages"]
        source = row.get("source", "?")
        prompt_msgs = messages[:-1]
        target = messages[-1]["content"].strip()
        reply = generate_reply(
            model,
            tokenizer,
            prompt_msgs,
            temperature=0.0,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=1.1,
        )
        target_l, reply_l = target.lower(), reply.strip().lower()
        exact = int(reply_l == target_l)
        hit = int(target_l in reply_l)
        s = stats.setdefault(source, {"n": 0, "hit": 0, "exact": 0})
        s["n"] += 1
        s["hit"] += hit
        s["exact"] += exact
        if not hit and len(failures.setdefault(source, [])) < args.show_failures:
            q = prompt_msgs[-1]["content"]
            failures[source].append(f"{q!r} -> {reply.strip()!r} (want {target!r})")

    print(f"\n{'source':10s} {'n':>4s} {'contains':>10s} {'exact':>8s}")
    tot = {"n": 0, "hit": 0, "exact": 0}
    for source in sorted(stats):
        s = stats[source]
        tot["n"] += s["n"]
        tot["hit"] += s["hit"]
        tot["exact"] += s["exact"]
        print(
            f"{source:10s} {s['n']:4d} {s['hit'] / s['n']:9.0%} {s['exact'] / s['n']:8.0%}"
        )
    print(f"{'ALL':10s} {tot['n']:4d} {tot['hit'] / max(1, tot['n']):9.0%} {tot['exact'] / max(1, tot['n']):8.0%}")

    if args.show_failures > 0:
        for source in sorted(failures):
            if failures[source]:
                print(f"\n{source} failures:")
                for line in failures[source]:
                    print(f"  {line}")


if __name__ == "__main__":
    main()
