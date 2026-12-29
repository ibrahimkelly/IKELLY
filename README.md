# KellyLM

**A small language model built from scratch in PyTorch** — byte-level BPE tokenizer, Llama-style transformer, pretraining loop, chat fine-tuning, terminal chat, and a local web UI. No `transformers`, no pretrained weights, no borrowed model code.

KellyLM is a complete, hackable LLM stack that trains on your own computer. The included base model has **5.9M parameters**, was trained from random initialization on ~22 MB of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on an Apple M1 Pro (MPS) in about 17 minutes, and then chat-tuned with supervised fine-tuning.

> **Honest scope:** this is a tiny model (roughly 1/3,000th the size of GPT-3) trained on a small synthetic children's-story corpus. It writes short simple stories, answers simple questions, does small arithmetic, and chats in short sentences. It is a real language model — not a wrapper around someone else's.

---

## Highlights

- **Everything is implemented here**: byte-level BPE tokenizer (trained with an inverted index + lazy heap), decoder-only transformer with RMSNorm, RoPE, SwiGLU, grouped-query attention and a KV cache, AdamW + cosine LR schedule, top-k/top-p/temperature/repetition-penalty sampling, and masked supervised fine-tuning.
- **Trained on this Mac**: `kellylm-micro` (5.9M params) + `kellylm-chat` (same weights, chat fine-tuned). Checkpoints are self-contained `.pt` files with the model config and tokenizer embedded.
- **Three ways to use it**: `kellylm chat` (terminal), `kellylm serve` (local web UI + SSE streaming API, stdlib only), or the Python API.
- **Reproducible**: one command ([`scripts/train_kellylm.sh`](scripts/train_kellylm.sh)) rebuilds everything from the raw text download to the chat model.
- **Tested**: 28 pytest tests covering tokenizer round-trips, causality, KV-cache equivalence, sampling, data batching, chat markup + data upsampling, and an end-to-end train → SFT smoke test.

## Quick start

```bash
cd ~/Projects/KellyLM
uv sync                                 # creates .venv with torch + numpy

uv run kellylm chat                     # terminal chat with checkpoints/kellylm-chat/best.pt
uv run kellylm serve                    # web UI at http://127.0.0.1:8000
```

The trained checkpoints live in `checkpoints/` and are gitignored. On this machine they are already there; on a fresh clone run `./scripts/train_kellylm.sh` first (~17 minutes on an M1 Pro), or copy over the `checkpoints/` folder.

Or talk to the base model directly:

```bash
uv run kellylm generate "Once upon a time" --checkpoint checkpoints/kellylm-micro/best.pt
uv run kellylm info                     # architecture, parameter count, training metadata
```

> `kellylm chat` and `kellylm serve` default to the chat fine-tune (`checkpoints/kellylm-chat/best.pt`), falling back to the base model if no chat checkpoint exists.

## Model sizes

Presets live in `kellylm/config.py`. All use the same 4096-token tokenizer.

| Preset   | Parameters | Non-embedding | Layers | d_model | Heads (KV) | d_ff | Context |
|----------|-----------:|--------------:|-------:|--------:|-----------:|-----:|--------:|
| `nano`   | 1,311,872  | 787,584       | 4      | 128     | 4 (2)      | 384  | 256     |
| `micro`  | 5,868,800  | 4,820,224     | 6      | 256     | 4 (4)      | 704  | 512     |
| `small`  | 14,162,304 | 12,589,440    | 8      | 384     | 6 (2)      | 1024 | 512     |
| `medium` | 37,499,392 | 35,402,240    | 12     | 512     | 8 (4)      | 1408 | 1024    |

`micro` is the trained default (about 28 MB on disk, self-contained with tokenizer). The base checkpoint is `checkpoints/kellylm-micro/best.pt`; the chat fine-tune is `checkpoints/kellylm-chat/best.pt`.

## How it works

### Architecture (`kellylm/model.py`)

A Llama-style decoder-only transformer:

- **Token embedding** (tied with the output head) + **RMSNorm** (float32 accumulation)
- **Rotary position embeddings (RoPE)** — half-split rotation applied to Q and K
- **Causal self-attention** via `F.scaled_dot_product_attention`, with **grouped-query attention** (KV heads expanded to query heads) and an optional **KV cache** (chunked prefill and single-token steps both supported)
- **SwiGLU** feed-forward network (`down_proj(silu(gate_proj(x)) * up_proj(x))`)
- Pre-norm residual blocks, final RMSNorm, linear LM head
- GPT-2-style init (σ = 0.02) with residual output projections scaled by `1/sqrt(2*n_layers)`

### Tokenizer (`kellylm/tokenizer.py`)

- Byte-level BPE trained **from scratch**: ids `0..255` are raw bytes (any UTF-8 text can be encoded), then 3836 learned merges, then 4 special tokens.
- Special tokens: `<|endoftext|>`, `<|system|>`, `<|user|>`, `<|assistant|>` (total vocab 4096).
- GPT-2-style regex pre-tokenization, per-piece encode cache, `bytes` table decoding.
- Training the tokenizer on the 22.5 MB corpus takes ~1 s; tokenizing the whole corpus takes ~1 s (~4.0 chars/token).

### Pretraining (`kellylm/train.py`, `kellylm/data.py`)

- Next-token prediction on 5.53M training tokens (last 2% held out for validation), random windows of 256 tokens.
- AdamW (β = 0.9/0.95, weight decay 0.1 on 2D+ weights only, no decay on norms/embeddings), linear warmup + cosine decay, grad clipping at 1.0.
- Periodic validation loss, sample generations, `best.pt` (lowest val loss) and `last.pt` (resumable, includes optimizer state).

### Chat fine-tuning (`kellylm/sft.py`, `scripts/make_chat_data.py`)

- Chat markup (see `kellylm/chat_template.py`):

  ```
  <|system|>You are KellyLM, a small, friendly AI assistant built from scratch...<|endoftext|>
  <|user|>Hello!<|endoftext|>
  <|assistant|>Hello! I'm KellyLM. How can I help you today?<|endoftext|>
  <|assistant|>            <- generation prompt
  ```

- 503 unique synthetic chat examples: persona/small-talk (50), simple arithmetic (203), general Q&A (62), jokes (18), facts/opposites (12), 140 story prompts paired with TinyStories stories (≤ 120 words), and 18 multi-turn conversations.
- Short examples are upsampled so they are not drowned out by long stories (a story is ~150 tokens, a math fact ~12): math ×6, jokes/facts ×4, persona/general/multi-turn ×3, stories ×1 → 1,868 rows. The flattened rows are then pre-shuffled deterministically (`--shuffle-seed 7`) before SFT (which splits off 5% for validation and shuffles batches).
- Loss is computed **only** on assistant tokens (plus their trailing `<|endoftext|>`); everything else is masked with `-100`.
- At inference, generation stops on `<|endoftext|>`, `<|user|>`, or `<|system|>`.

## Training from scratch

One command (about 17–18 minutes total on an M1 Pro):

```bash
./scripts/train_kellylm.sh                  # micro preset, 7 pretraining epochs, 4 SFT epochs
# or: PRESET=small EPOCHS=4 ./scripts/train_kellylm.sh
```

Or step by step:

```bash
uv sync
uv run python scripts/download_data.py                      # TinyStories valid split (~22.5 MB)
uv run kellylm tokenize --input data/raw/tinystories_valid.txt \
    --out-dir data/processed --vocab-size 4096 --max-chars 0

uv run kellylm train --preset micro --epochs 7 --lr 1.5e-3 \
    --warmup-ratio 0.03 --eval-interval 100 --save-interval 250

uv run python scripts/make_chat_data.py                     # data/chat/chat.jsonl (503 examples → 1,868 rows)
uv run kellylm sft --base checkpoints/kellylm-micro/best.pt \
    --data data/chat/chat.jsonl --epochs 4 --lr 4e-4
uv run python scripts/eval_chat.py                          # held-out sanity check
```

Training uses fixed seeds; small hardware/driver differences may shift the exact numbers slightly, but the recipe is the one that produced the results below.

## Results

### Pretraining (KellyLM-micro, 5.9M params)

Run on an Apple M1 Pro (16 GB) via MPS:

| Setting | Value |
|---|---|
| Parameters | 5,868,800 (4,820,224 non-embedding) — 6 layers, d_model 256, 4 heads, d_ff 704, context 512 |
| Corpus | TinyStories validation split, 22.5 MB → 5,640,830 tokens (vocab 4096) |
| Split | 5,528,014 train / 112,816 val tokens |
| Training | 7 epochs · 4,723 steps · batch 32 × 256 tokens (8,192 tokens/step) · 38,690,816 tokens seen |
| Optimizer | AdamW, lr 1.5e-3, 3% linear warmup then cosine to 1.5e-4, weight decay 0.1, grad clip 1.0 |
| Time | 997 s (~16.6 min), ~38.8k tokens/s average |
| Best checkpoint | step 4,723 — **val loss 1.8220, perplexity 6.2** |

Validation loss over training:

| Step | 100 | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 4,723 |
|---|---|---|---|---|---|---|---|
| Val loss | 3.7982 | 2.5026 | 2.1999 | 1.9775 | 1.8768 | 1.8293 | **1.8220** |
| Perplexity | 44.6 | 12.2 | 9.0 | 7.2 | 6.5 | 6.2 | **6.2** |

Base model samples (`uv run kellylm generate "Once upon a time" -c checkpoints/kellylm-micro/best.pt --max-new-tokens 110 --seed 7 --temperature 0.8`):

> Once upon a time, in a small house, there lived an ordinary girl named Lily. She loved to play with her toys and watch the birds outside. One day, she found a thick, old box under a big tree. The box was full of oxygen inside and it had many colors.
> Lily opened the box and discovered a new word. It was a shiny stone. The stone said, "Shrink". Lily liked the stone. It was pretty and colorful. She showed the stone to her friend Tom. They played with the stone

(Yes, "the box was full of oxygen inside" — it is a 5.9M-parameter model.)

### Chat fine-tuning (KellyLM-chat)

Supervised fine-tuning from `checkpoints/kellylm-micro/best.pt` on `data/chat/chat.jsonl`:

| Setting | Value |
|---|---|
| Data | 503 unique examples → 1,868 rows after upsampling → 1,775 train / 93 val |
| Training | 4 epochs · 444 steps · batch 16 · max sequence 384 tokens · lr 4e-4 (5% warmup, cosine to 10%) |
| Time | 34.2 s on MPS (~0.08 s/step) |
| Best checkpoint | final step 444 — **val loss 0.5643, perplexity 1.76** |

Validation loss by epoch: 4.7755 (base model before SFT) → 0.6352 (epoch 1) → 0.6361 (2) → 0.5687 (3) → **0.5643 (4)**.

Held-out accuracy from `uv run python scripts/eval_chat.py` (the 93 validation rows, greedy decoding; "correct" = reference answer appears in the reply):

| Source | n | Correct |
|---|---:|---:|
| math | 64 | 69% |
| persona | 7 | 86% |
| general | 9 | 56% |
| multi-turn | 3 | 100% |
| facts | 2 | 50% |
| jokes | 2 | 50% |
| story | 6 | 0% (verbatim) |
| **all** | **93** | **65%** |

Stories are 0% verbatim by design — the model writes a new story rather than reproducing the held-out one. The sample counts for the small categories are tiny, so treat the per-category percentages loosely. A separate sanity pass over 60 sampled prompts per category (same synthetic data, not held out) gave 38/60 on math, 60/60 persona, 57/60 general, and 24/60 jokes with greedy decoding.

Example chat outputs (`temperature 0.7`, `top_p 0.95`, `seed 42`):

| User | KellyLM |
|---|---|
| Hello! | Hello! I'm KellyLM. How can I help you today? |
| What is your name? | My name is KellyLM! I'm a small language model built from scratch. |
| Who made you? | I was built from scratch by Ibrahim as a small language model. |
| What is 4 times 3? | 4 * 3 = 12. |
| Tell me a joke. | What do you call a fish with no eyes? A fsh! |
| Say hello in French. | Bonjour! |

Multi-turn memory:

```
user: Hi! My name is Sara.
kellylm: Hello Sara! Nice to meet you.
user: What is my name?
kellylm: Your name is Sara.
```

Story generation (`Tell me a story about a cat.`, `temperature 0.7`, `seed 42`):

> Once upon a time, there was a stubborn dog named Bob. Bob loved to play with his red ball. One day, he took his ball to the park to have some fun. At the park, Bob saw a big turn. He was very alert and careful. He didn't want to lose his red ball. But then, something unexpected happened. The turn room started to move! It was not just a red ball, but a green turtle! The turtle said, "Hi, I am Tim the Turtle. Let's play!" Bob was so happy to meet Tim. They played together all day, running and jumping like birds. They had a lot of fun and became best friends.

**What it still gets wrong.** The arithmetic is real but unreliable: in the same sample pass it answered `3 + 4` with `3 + 4 = 8.` and `8 - 3` with `8 - 3 = 6.`, and it sometimes swaps opposites (`What is the opposite of hot?` → `The opposite of cold is hot.`). Stories drift in logic and occasionally repeat or invent odd words. That is the honest ceiling of a 5.9M-parameter model on this data budget.

## Project layout

```
KellyLM/
├── kellylm/
│   ├── config.py         # ModelConfig + size presets
│   ├── model.py          # transformer: RMSNorm, RoPE, GQA attention, SwiGLU, KV cache
│   ├── tokenizer.py      # byte-level BPE from scratch (train / encode / decode / save)
│   ├── data.py           # corpus tokenization + memmapped TokenDataset
│   ├── train.py          # pretraining loop (AdamW, cosine LR, eval, checkpointing)
│   ├── sft.py            # masked supervised fine-tuning on chat data
│   ├── generate.py       # sampling: temperature, top-k, top-p, repetition penalty
│   ├── chat_template.py  # chat markup + SFT example builder
│   ├── chat.py           # ChatSession + terminal REPL
│   ├── server.py         # stdlib HTTP server: web UI + JSON/SSE API
│   ├── checkpoint.py     # save/load self-contained checkpoints
│   ├── cli.py            # `kellylm` command line interface
│   └── web/index.html    # single-file chat UI (vanilla JS/CSS, no dependencies)
├── scripts/
│   ├── download_data.py  # fetch TinyStories
│   ├── make_chat_data.py # build the SFT dataset (upsampling + deterministic shuffle)
│   ├── eval_chat.py      # held-out chat accuracy check
│   └── train_kellylm.sh  # full pipeline
├── tests/                # pytest suite (28 tests)
├── data/
│   ├── raw/              # gitignored: TinyStories text download
│   ├── processed/        # gitignored: tokenizer.json, tokens.bin, meta.json
│   └── chat/chat.jsonl   # tracked: generated chat SFT rows (reproducible via make_chat_data.py)
└── checkpoints/          # gitignored: kellylm-micro/, kellylm-chat/
```

## CLI reference

| Command | What it does |
|---|---|
| `kellylm tokenize --input FILE` | Train a BPE tokenizer on `FILE` and write `data/tokenizer.json` + tokenized `tokens.bin` |
| `kellylm train --preset micro --epochs 7` | Pretrain from scratch; writes `checkpoints/kellylm-<preset>/{best,last}.pt` |
| `kellylm sft --base CKPT --data JSONL` | Chat fine-tune a pretrained checkpoint; writes `checkpoints/kellylm-chat/{best,last}.pt` |
| `kellylm generate "prompt" -c CKPT` | Sample a continuation from a base model (`--temperature`, `--top-p`, `--top-k`, `--seed`) |
| `kellylm chat -c CKPT` | Terminal chat REPL (`/reset`, `/system`, `/temp`, `/maxtokens`, `/history`, `/quit`) |
| `kellylm serve -c CKPT --port 8000` | Local web UI and HTTP API |
| `kellylm info -c CKPT` | Print architecture, parameter count, tokenizer and training metadata |

Every command accepts `--device {auto,mps,cuda,cpu}` and `--checkpoint/-c`. Run `kellylm <command> --help` for all options.

Helper scripts:

| Script | What it does |
|---|---|
| `scripts/download_data.py` | Download the TinyStories validation split into `data/raw/` (~22.5 MB) |
| `scripts/make_chat_data.py` | Regenerate `data/chat/chat.jsonl` (503 unique examples → 1,868 upsampled, deterministically shuffled rows) |
| `scripts/eval_chat.py` | Score a chat checkpoint on the held-out SFT split (`--split all` for the full synthetic set) |
| `scripts/train_kellylm.sh` | Run the whole pipeline end to end (`PRESET=`, `EPOCHS=`, `SFT_EPOCHS=`, `DEVICE=` env vars override defaults) |

## Using KellyLM from Python

```python
from kellylm.checkpoint import load_checkpoint
from kellylm.chat import ChatSession

model, tokenizer, meta = load_checkpoint("checkpoints/kellylm-chat/best.pt")
session = ChatSession(model, tokenizer)

print(session.reply("What is your name?"))
print(session.reply("Tell me a story about a cat."))   # remembers the conversation
```

For raw pretraining-style completion:

```python
from kellylm.generate import generate_text
text = generate_text(model, tokenizer, "Once upon a time", max_new_tokens=120, temperature=0.8)
```

## HTTP API

`kellylm serve` exposes:

- `GET /api/info` → model metadata (parameters, layers, context, device, ...)
- `POST /api/chat` with `{"messages": [{"role": "user", "content": "Hello!"}], "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 220, "stream": true}`

```bash
# streaming (Server-Sent Events): data: {"delta": "..."} ... data: [DONE]
curl -N -X POST http://127.0.0.1:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Tell me a story about a cat."}],"stream":true}'

# non-streaming: {"reply": "..."}
curl -s -X POST http://127.0.0.1:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 3 + 4?"}]}'
```

## Tests

```bash
uv run pytest                              # 28 tests
uv run python scripts/eval_chat.py         # held-out chat sanity check
```

## Limitations & ideas

- **It's tiny.** 5.9M parameters and ~39M training tokens is a demo scale; expect simple grammar and frequent nonsense beyond short, familiar prompts. It cannot reason or follow arbitrary instructions reliably.
- **No safety tuning, no RLHF/RLAIF.** It will happily complete anything story-like, and it only refuses things it never learned to produce.
- **Corpus bias.** All world knowledge comes from TinyStories (simple children's stories) plus the small hand-written chat set, so general knowledge is extremely limited.
- **Context is small.** 512 tokens for `micro`; the chat prompt builder drops the oldest turns when the window fills.
- **Ideas to push it further:** train `small`/`medium` for more tokens, add more diverse corpora and larger chat sets, longer context, gradient accumulation on bigger batches, LoRA fine-tuning, quantization for faster CPU inference, speculative decoding, or a proper evaluation harness (perplexity on held-out sets, story-quality rating).
