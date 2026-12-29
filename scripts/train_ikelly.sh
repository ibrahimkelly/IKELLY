#!/usr/bin/env bash
# Full IKELLY pipeline: download data -> train tokenizer -> tokenize -> pretrain -> chat data -> SFT -> eval
#
# Usage:
#   ./scripts/train_ikelly.sh                        # 24M base preset, 120 MB train slice, 1.2 epochs
#   PRESET=micro MAX_MB=25 EPOCHS=3 ./scripts/train_ikelly.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PRESET="${PRESET:-base}"
MAX_MB="${MAX_MB:-120}"
EPOCHS="${EPOCHS:-1.2}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-auto}"
SFT_EPOCHS="${SFT_EPOCHS:-5}"

echo "==> [1/5] Installing dependencies"
uv sync

echo "==> [2/5] Downloading TinyStories train slice (${MAX_MB} MB)"
uv run python scripts/download_data.py --split train --max-mb "$MAX_MB"

echo "==> [3/5] Training BPE tokenizer + tokenizing corpus"
uv run ikelly tokenize --input data/raw/tinystories_train.txt --out-dir data/processed \
  --vocab-size 4096 --max-chars 25000000

echo "==> [4/5] Pretraining IKELLY ($PRESET, $EPOCHS epochs, full context)"
mkdir -p "checkpoints/ikelly-$PRESET"
uv run ikelly train --preset "$PRESET" --epochs "$EPOCHS" --lr 1e-3 --warmup-ratio 0.04 \
  --eval-interval 100 --save-interval 250 --device "$DEVICE" --dtype "$DTYPE" \
  | tee "checkpoints/ikelly-$PRESET/train.log"

echo "==> [5/5] Building zero-leakage chat data + supervised fine-tuning"
uv run python scripts/make_chat_data.py
mkdir -p checkpoints/ikelly-chat
uv run ikelly sft --base "checkpoints/ikelly-$PRESET/best.pt" --data data/chat/chat.jsonl \
  --epochs "$SFT_EPOCHS" --lr 4e-4 --batch-size 16 --block-size 512 --device "$DEVICE" --dtype "$DTYPE" \
  | tee checkpoints/ikelly-chat/sft.log
uv run python scripts/eval_chat.py --checkpoint checkpoints/ikelly-chat/best.pt

echo
echo "Done! Try:"
echo "  uv run ikelly chat                     # terminal chat"
echo "  uv run ikelly serve                    # web UI at http://127.0.0.1:8000"
echo "  uv run ikelly generate --checkpoint checkpoints/ikelly-$PRESET/best.pt"
