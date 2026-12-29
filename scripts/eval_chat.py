#!/usr/bin/env python3
"""Zero-leakage accuracy and unseen generalization check for a chat-tuned IKELLY.

Evaluates:
  1. The strictly held-out unique validation split from `ikelly sft` (verifying
     0% overlap with the training set).
  2. An out-of-distribution / unseen generalization suite (novel multi-token
     names, unseen arithmetic combinations & phrasings, and 2-step follow-ups).

Usage:
    uv run python scripts/eval_chat.py
    uv run python scripts/eval_chat.py --checkpoint checkpoints/ikelly-chat/best.pt --split all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ikelly.chat import generate_reply  # noqa: E402
from ikelly.checkpoint import load_checkpoint  # noqa: E402
from ikelly.sft import (  # noqa: E402
    _canonical_messages_key,
    load_unique_chat_rows,
    split_unique_chat_rows,
)

SFT_SEED = 1337
VAL_FRACTION = 0.05


def build_unseen_suite() -> list[tuple[str, list[dict], list[str]]]:
    """Return (category, prompt_messages, acceptable_substrings) for unseen prompts."""
    suite: list[tuple[str, list[dict], list[str]]] = []

    # 10 novel multi-token names not in make_chat_data.py
    novel_names = [
        "Zayd", "Beatrice", "Nikolai", "Aaliyah", "Sebastian",
        "Valeria", "Tobias", "Freya", "Hassan", "Camille",
    ]
    for name in novel_names:
        msgs = [
            {"role": "user", "content": f"Hi! My name is {name}."},
            {"role": "assistant", "content": f"Hello {name}! Nice to meet you."},
            {"role": "user", "content": "What is my name?"},
        ]
        suite.append(("novel_name", msgs, [name.lower()]))

    # 12 novel arithmetic prompts (checking exact numerical result)
    novel_math = [
        ("What is 14 + 5?", ["= 19", "19."]),
        ("Calculate 17 - 9.", ["= 8", "8."]),
        ("What is 13 plus 6?", ["= 19", "19."]),
        ("Subtract 7 from 18.", ["= 11", "11."]),
        ("Multiply 6 by 7.", ["= 42", "42."]),
        ("What is 8 times 9?", ["= 72", "72."]),
        ("Add 12 and 7.", ["= 19", "19."]),
        ("What is 20 minus 13?", ["= 7", "7."]),
        ("15 + 4 = ?", ["= 19", "19."]),
        ("What is 24 divided by 6?", ["= 4", "4."]),
        ("Calculate 9 * 4.", ["= 36", "36."]),
        ("What is 19 - 11?", ["= 8", "8."]),
    ]
    for q, needles in novel_math:
        suite.append(("unseen_math", [{"role": "user", "content": q}], needles))

    # 6 two-step multi-turn follow-ups
    followups = [
        (
            [
                {"role": "user", "content": "My favorite color is crimson."},
                {"role": "assistant", "content": "Nice choice! Crimson is wonderful."},
                {"role": "user", "content": "What is my favorite color?"},
            ],
            ["crimson"],
        ),
        (
            [
                {"role": "user", "content": "I live in Montreal."},
                {"role": "assistant", "content": "Montreal sounds like a great city!"},
                {"role": "user", "content": "Where do I live?"},
            ],
            ["montreal"],
        ),
        (
            [
                {"role": "user", "content": "What is 6 + 5?"},
                {"role": "assistant", "content": "6 + 5 = 11."},
                {"role": "user", "content": "Now add 4 to that."},
            ],
            ["= 15", "15."],
        ),
        (
            [
                {"role": "user", "content": "What is 14 - 4?"},
                {"role": "assistant", "content": "14 - 4 = 10."},
                {"role": "user", "content": "Now subtract 3 from that."},
            ],
            ["= 7", "7."],
        ),
    ]
    for msgs, needles in followups:
        suite.append(("followup", msgs, needles))

    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--checkpoint", default="checkpoints/ikelly-chat/best.pt")
    parser.add_argument("--data", default="data/chat/chat.jsonl")
    parser.add_argument("--split", choices=["val", "all"], default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0, help="cap examples per source (0 = no cap)")
    parser.add_argument("--show-failures", type=int, default=3, help="print up to N failures per source")
    parser.add_argument("--no-unseen", action="store_true", help="skip the extra unseen generalization suite")
    args = parser.parse_args()

    unique_rows = load_unique_chat_rows(args.data)
    train_rows, val_rows = split_unique_chat_rows(unique_rows, val_fraction=VAL_FRACTION, seed=SFT_SEED)
    train_keys = {_canonical_messages_key(r["messages"]) for r in train_rows}
    val_keys = {_canonical_messages_key(r["messages"]) for r in val_rows}
    overlap = len(train_keys & val_keys)

    rows = val_rows if args.split == "val" else unique_rows
    if args.limit > 0:
        by_src: dict[str, list[dict]] = {}
        for row in rows:
            by_src.setdefault(row.get("source", ""), []).append(row)
        rows = [r for pool in by_src.values() for r in pool[: args.limit]]

    model, tokenizer, meta = load_checkpoint(args.checkpoint, device=args.device)
    print(
        f"Checkpoint: {args.checkpoint} (params {model.num_parameters():,}, step {meta.get('step')}, "
        f"kind {(meta.get('extra') or {}).get('kind')})\n"
        f"Split: {args.split} ({len(rows)} unique examples | train/val overlap = {overlap})"
    )

    # Build valid answer pools for open-ended prompt families (persona/jokes/facts)
    # where one of several curated answers is equally valid for the prompt group.
    from scripts.make_chat_data import PERSONA

    persona_group_by_prompt: dict[str, set[str]] = {}
    for prompts, answers in PERSONA:
        ans_set = {a.strip().lower() for a in answers}
        for p in prompts:
            persona_group_by_prompt[p.strip().lower()] = ans_set

    pool_by_source: dict[str, set[str]] = {}
    for r in unique_rows:
        src = r.get("source", "")
        if src in ("jokes", "facts"):
            pool_by_source.setdefault(src, set()).add(r["messages"][-1]["content"].strip().lower())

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
        if not hit and source == "math" and "=" in target_l:
            rhs = target_l.split("=")[-1].strip()
            if f"= {rhs}" in reply_l or reply_l == rhs.rstrip("."):
                hit = 1
        if not hit and source in ("jokes", "facts"):
            if reply_l in pool_by_source.get(source, set()):
                hit = 1
        if not hit and source == "persona":
            q_key = prompt_msgs[-1]["content"].strip().lower()
            if reply_l in persona_group_by_prompt.get(q_key, set()):
                hit = 1
        s = stats.setdefault(source, {"n": 0, "hit": 0, "exact": 0})
        s["n"] += 1
        s["hit"] += hit
        s["exact"] += exact
        if not hit and len(failures.setdefault(source, [])) < args.show_failures:
            q = prompt_msgs[-1]["content"]
            failures[source].append(f"{q!r} -> {reply.strip()!r} (want {target!r})")

    print(f"\n{'source':12s} {'n':>4s} {'match':>10s} {'exact':>8s}")
    tot = {"n": 0, "hit": 0, "exact": 0}
    non_story = {"n": 0, "hit": 0}
    for source in sorted(stats):
        s = stats[source]
        tot["n"] += s["n"]
        tot["hit"] += s["hit"]
        tot["exact"] += s["exact"]
        if source != "story":
            non_story["n"] += s["n"]
            non_story["hit"] += s["hit"]
        print(f"{source:12s} {s['n']:4d} {s['hit'] / s['n']:9.0%} {s['exact'] / s['n']:8.0%}")
    print(f"{'NON-STORY':12s} {non_story['n']:4d} {non_story['hit'] / max(1, non_story['n']):9.0%} {'-':>8s}")
    print(f"{'ALL':12s} {tot['n']:4d} {tot['hit'] / max(1, tot['n']):9.0%} {tot['exact'] / max(1, tot['n']):8.0%}")

    if args.show_failures > 0:
        for source in sorted(failures):
            if source == "story":
                continue
            if failures[source]:
                print(f"\n{source} failures:")
                for line in failures[source]:
                    print(f"  {line}")

    if not args.no_unseen:
        suite = build_unseen_suite()
        u_stats: dict[str, dict[str, int]] = {}
        u_fail: list[str] = []
        for cat, msgs, needles in suite:
            rep = generate_reply(
                model, tokenizer, msgs, temperature=0.0, max_new_tokens=48, repetition_penalty=1.1
            )
            rep_l = rep.strip().lower()
            ok = int(any(nd in rep_l for nd in needles))
            st = u_stats.setdefault(cat, {"n": 0, "hit": 0})
            st["n"] += 1
            st["hit"] += ok
            if not ok and len(u_fail) < 8:
                u_fail.append(f"[{cat}] {msgs[-1]['content']!r} -> {rep.strip()!r} (want {needles[0]!r})")

        print(f"\n--- Unseen OOD Generalization Suite ({len(suite)} novel prompts) ---")
        u_tot_n = sum(v["n"] for v in u_stats.values())
        u_tot_h = sum(v["hit"] for v in u_stats.values())
        for cat in sorted(u_stats):
            st = u_stats[cat]
            print(f"  {cat:12s} {st['hit']:2d}/{st['n']:2d} ({st['hit'] / st['n']:4.0%})")
        print(f"  {'TOTAL':12s} {u_tot_h:2d}/{u_tot_n:2d} ({u_tot_h / max(1, u_tot_n):4.0%})")
        if u_fail and args.show_failures > 0:
            print("  unseen failures:")
            for line in u_fail:
                print(f"    {line}")


if __name__ == "__main__":
    main()
