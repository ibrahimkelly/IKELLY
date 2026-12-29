"""Command line interface for IKELLY.

Usage:
    ikelly tokenize --input data/raw/tinystories_valid.txt --out-dir data/processed
    ikelly train --preset micro --epochs 3
    ikelly sft --base checkpoints/ikelly-micro/best.pt --data data/chat/chat.jsonl
    ikelly generate "Once upon a time" -c checkpoints/ikelly-micro/best.pt
    ikelly chat
    ikelly serve
    ikelly info
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields, replace
from pathlib import Path

from . import __version__
from .chat_template import DEFAULT_SYSTEM_PROMPT
from .checkpoint import find_default_checkpoint
from .config import DEFAULT_PRESET, PRESETS


def _add_checkpoint_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-c", "--checkpoint", default=None,
        help="Path to a .pt checkpoint (default: best available, preferring checkpoints/ikelly-chat/best.pt)",
    )


def _resolve_checkpoint(arg: str | None, *, prefer_chat: bool = True) -> str:
    if arg:
        return arg
    found = find_default_checkpoint("checkpoints", prefer_chat=prefer_chat)
    if not found:
        sys.exit(
            "No checkpoint found. Train a model first:\n"
            "  ikelly tokenize --input data/raw/tinystories_train.txt --out-dir data/processed\n"
            "  ikelly train --preset base --epochs 1.2"
        )
    return found


def _cfg_from_args(cls, args):
    base = cls()
    kwargs = {}
    for f in fields(cls):
        val = getattr(args, f.name, None)
        if val is not None:
            kwargs[f.name] = val
    return replace(base, **kwargs)


# --------------------------------------------------------------------- commands
def cmd_tokenize(args: argparse.Namespace) -> None:
    from .data import tokenize_corpus
    from .tokenizer import BPETokenizer

    text = Path(args.input).read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        sys.exit(f"Input file is empty: {args.input}")
    sample = text[: args.max_chars] if args.max_chars else text
    print(
        f"Training byte-level BPE tokenizer: vocab_size={args.vocab_size}, "
        f"sample={len(sample) / 1e6:.1f} MB of {len(text) / 1e6:.1f} MB",
        flush=True,
    )
    tok = BPETokenizer.train(sample, vocab_size=args.vocab_size)
    tok.save(args.tokenizer_out)
    print(f"Tokenizer saved: {args.tokenizer_out}  ({tok})")

    meta = tokenize_corpus(args.input, tok, args.out_dir, val_fraction=args.val_fraction)
    print(
        f"Dataset ready: {meta['num_tokens']:,} tokens ({meta['dtype']}) in {args.out_dir}  "
        f"| chars/token ~ {len(text) / max(1, meta['num_tokens']):.2f}"
    )


def cmd_train(args: argparse.Namespace) -> None:
    from .train import TrainConfig, train

    cfg = _cfg_from_args(TrainConfig, args)
    if args.out_dir is None:
        cfg.out_dir = f"checkpoints/ikelly-{cfg.preset}"
    train(cfg)


def cmd_sft(args: argparse.Namespace) -> None:
    from .sft import SFTConfig, sft

    cfg = _cfg_from_args(SFTConfig, args)
    if args.out_dir is None:
        cfg.out_dir = "checkpoints/ikelly-chat"
    if args.base_checkpoint is None:
        cfg.base_checkpoint = _resolve_checkpoint(None, prefer_chat=False)
    sft(cfg)


def cmd_generate(args: argparse.Namespace) -> None:
    from .checkpoint import load_checkpoint
    from .generate import generate_text

    checkpoint = _resolve_checkpoint(args.checkpoint, prefer_chat=False)
    model, tokenizer, meta = load_checkpoint(checkpoint, device=args.device)
    out = generate_text(
        model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k or None, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty, seed=args.seed,
    )
    print(args.prompt + out)


def cmd_chat(args: argparse.Namespace) -> None:
    from .chat import run_chat_repl

    checkpoint = _resolve_checkpoint(args.checkpoint)
    system = args.system if args.system is not None else DEFAULT_SYSTEM_PROMPT
    run_chat_repl(
        checkpoint, system=system or None, temperature=args.temperature, top_p=args.top_p,
        max_new_tokens=args.max_new_tokens, device=args.device,
    )


def cmd_serve(args: argparse.Namespace) -> None:
    from .server import run_server

    checkpoint = _resolve_checkpoint(args.checkpoint)
    run_server(checkpoint, host=args.host, port=args.port, device=args.device)


def cmd_info(args: argparse.Namespace) -> None:
    from .checkpoint import load_checkpoint

    checkpoint = _resolve_checkpoint(args.checkpoint)
    model, tokenizer, meta = load_checkpoint(checkpoint, device="cpu")
    cfg = model.config
    print(f"Checkpoint: {checkpoint}")
    print(f"  architecture : IKELLY (Llama-style decoder-only transformer)")
    print(f"  parameters   : {model.num_parameters():,} total ({model.num_parameters(non_embedding=True):,} non-embedding)")
    print(f"  layers       : {cfg.n_layers} | d_model {cfg.d_model} | heads {cfg.n_heads} (kv {cfg.n_kv_heads}) | d_ff {cfg.d_ff}")
    print(f"  context      : {cfg.max_seq_len} tokens | rope theta {cfg.rope_theta:g}")
    print(f"  vocab        : {cfg.vocab_size} (tokenizer: {tokenizer.vocab_size}, {len(tokenizer.merges)} merges, {len(tokenizer.special_tokens)} special)")
    print(f"  trained step : {meta.get('step')} | val loss: {meta.get('val_loss')}")
    extra = meta.get("extra") or {}
    if extra.get("kind"):
        print(f"  kind         : {extra['kind']} | tokens seen: {extra.get('tokens_seen', 'n/a')}")


# ----------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ikelly", description="IKELLY — a small language model built from scratch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"ikelly {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # tokenize
    p = sub.add_parser("tokenize", help="Train a BPE tokenizer and tokenize a text corpus")
    p.add_argument("--input", required=True, help="Input UTF-8 text file")
    p.add_argument("--out-dir", default="data/processed", help="Where to write the tokenized dataset")
    p.add_argument("--tokenizer-out", default="data/tokenizer.json", help="Where to save the tokenizer")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--max-chars", type=int, default=8_000_000, help="Characters from the start of the file used to train BPE (0 = all)")
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.set_defaults(func=cmd_tokenize)

    # train
    p = sub.add_parser("train", help="Pretrain a IKELLY model from scratch")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None, help=f"Model size preset (default {DEFAULT_PRESET})")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--out-dir", default=None, help="Output directory (default checkpoints/ikelly-<preset>)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None, help="Training context length")
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--steps", dest="max_steps", type=int, default=None, help="Total optimizer steps (overrides --epochs)")
    p.add_argument("--epochs", type=float, default=None, help="Epochs over the training split (used when --steps is not set)")
    p.add_argument("--lr", dest="learning_rate", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--sample-prompt", default=None)
    p.add_argument("--sample-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--resume", default=None, help="Resume from a checkpoint (e.g. checkpoints/ikelly-base/last.pt)")
    p.set_defaults(func=cmd_train)

    # sft
    p = sub.add_parser("sft", help="Supervised fine-tune a pretrained model into a chat model")
    p.add_argument("--base", dest="base_checkpoint", default=None, help="Base checkpoint to fine-tune")
    p.add_argument("--data", dest="data_path", default=None, help="Chat data JSONL")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None, help="Max sequence length for chat examples")
    p.add_argument("--lr", dest="learning_rate", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--val-fraction", type=float, default=None)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--sample-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16", "float32"])
    p.set_defaults(func=cmd_sft)

    # generate
    p = sub.add_parser("generate", help="Continue a prompt with a base model")
    p.add_argument("prompt", nargs="?", default="Once upon a time", help="Prompt text")
    _add_checkpoint_arg(p)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.set_defaults(func=cmd_generate)

    # chat
    p = sub.add_parser("chat", help="Chat with a fine-tuned IKELLY in the terminal")
    _add_checkpoint_arg(p)
    p.add_argument("--system", default=None, help="System prompt (default: built-in)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.set_defaults(func=cmd_chat)

    # serve
    p = sub.add_parser("serve", help="Serve a local chat web UI + JSON/SSE API")
    _add_checkpoint_arg(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.set_defaults(func=cmd_serve)

    # info
    p = sub.add_parser("info", help="Show checkpoint details")
    _add_checkpoint_arg(p)
    p.set_defaults(func=cmd_info)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
