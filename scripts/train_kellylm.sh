#!/usr/bin/env bash
# Full KellyLM pipeline: download data -> train tokenizer -> tokenize -> pretrain -> chat data -> SFT
#
# Usage:
#   ./scripts/train_kellylm.sh                 # micro preset, 7 epochs (default, ~20 min on an M1 Pro)
#   PRESET=small EPOCHS=4 ./scripts/train_kellylm.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PRESET="${PRESET:-micro}"
EPOCHS="${EPOCHS:-7}"
DEVICE="${DEVICE:-auto}"
SFT_EPOCHS="${SFT_EPOCHS:-4}"

echo "==> [1/5] Installing dependencies"
uv sync

echo "==> [2/5] Downloading TinyStories validation split"
uv run python scripts/download_data.py

echo "==> [3/5] Training BPE tokenizer + tokenizing corpus"
uv run kellylm tokenize --input data/raw/tinystories_valid.txt --out-dir data/processed \
  --vocab-size 4096 --max-chars 0

echo "==> [4/5] Pretraining KellyLM ($PRESET, $EPOCHS epochs)"
uv run kellylm train --preset "$PRESET" --epochs "$EPOCHS" --lr 1.5e-3 --warmup-ratio 0.03 \
  --eval-interval 100 --save-interval 250 --device "$DEVICE"

echo "==> [5/5] Building chat data + supervised fine-tuning"
uv run python scripts/make_chat_data.py
uv run kellylm sft --base "checkpoints/kellylm-$PRESET/best.pt" --data data/chat/chat.jsonl \
  --epochs "$SFT_EPOCHS" --lr 4e-4 --batch-size 16 --block-size 384 --device "$DEVICE"
uv run python scripts/eval_chat.py --checkpoint checkpoints/kellylm-chat/best.pt

echo
echo "Done! Try:"
echo "  uv run kellylm chat                     # terminal chat"
echo "  uv run kellylm serve                    # web UI at http://127.0.0.1:8000"
echo "  uv run kellylm generate --checkpoint checkpoints/kellylm-$PRESET/best.pt"
