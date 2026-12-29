# IKELLY

**A small language model built from scratch in PyTorch** — byte-level BPE tokenizer, Llama-style GQA transformer, `bfloat16` mixed-precision pretraining loop, zero-leakage chat fine-tuning, terminal chat, and a local web UI. No `transformers`, no pretrained weights, no borrowed model code.

IKELLY is a complete, hackable LLM stack that trains on your own computer. The default **`base` model has 24.0M parameters** (`12` layers, `3:1` grouped-query attention, `512`-token context), trained from random initialization on a 120 MB story-aligned slice (`30.1M` unique tokens) of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on an Apple M1 Pro (MPS `bfloat16`), and then chat-tuned with supervised fine-tuning.

> **Honest scope:** this is a compact local model (~24M parameters) trained on a synthetic story corpus plus a small curated instruction/chat dataset. It writes coherent short stories across its full 512-token context window, answers simple factual questions, recalls names/facts across multi-turn chats, and does basic arithmetic—with honest limitations documented below. It is a real language model built end-to-end from scratch.

---

## Highlights

- **Everything is implemented here**: Unicode-aware + single-digit byte-level BPE tokenizer (trained with an inverted index + lazy max-heap), decoder-only transformer with `float32` RMSNorm, RoPE, SwiGLU, native grouped-query attention (GQA) and a KV cache, `bfloat16` mixed-precision AdamW + cosine LR schedule, top-k/top-p/temperature/repetition-penalty sampling with cooperative stream cancellation, and per-example-balanced masked supervised fine-tuning.
- **Trained on this Mac**: `ikelly-base` (24.0M params, **val ppl 4.76**) + `ikelly-chat` (24.0M chat fine-tune; `ikelly-micro` 5.9M also supported). Checkpoints are self-contained `.pt` files (~96 MB on disk for `base`) with the model config and tokenizer embedded.
- **Three ways to use it**: `ikelly chat` (terminal), `ikelly serve` (local web UI + SSE streaming API, stdlib only), or the Python API.
- **Reproducible**: one command ([`scripts/train_ikelly.sh`](scripts/train_ikelly.sh)) rebuilds everything from streaming the training slice to evaluating the chat model.
- **Tested**: 32 `pytest` tests covering lossless Unicode/single-digit tokenization, causality, KV-cache equivalence, native GQA, checkpoint routing, zero-leakage SFT splitting, collapsed special-token re-initialization, cooperative cancellation, and an end-to-end train → SFT smoke test.

## Quick start

```bash
cd ~/Projects/IKELLY
uv sync                                 # creates .venv with torch + numpy

uv run ikelly chat                      # terminal chat with checkpoints/ikelly-chat/best.pt
uv run ikelly serve                     # web UI at http://127.0.0.1:8000
```

The trained checkpoints live in `checkpoints/` and are gitignored. On this machine they are already there; on a fresh clone run `./scripts/train_ikelly.sh` first, or train a fast 5.9M `micro` model in ~15 minutes with `PRESET=micro MAX_MB=25 EPOCHS=3 ./scripts/train_ikelly.sh`.

Or sample from the base pretrained model directly (`ikelly generate` automatically defaults to the base pretrained checkpoint rather than the chat checkpoint):

```bash
uv run ikelly generate "Once upon a time"
uv run ikelly info                      # architecture, parameter count, training metadata
```

## Model sizes

Presets live in `ikelly/config.py`. All use the same 4096-token tokenizer.

| Preset | Parameters | Non-embedding | Layers | d_model | Heads (KV) | d_ff | Context |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nano` | 1,311,872 | 787,584 | 4 | 128 | 4 (2) | 384 | 256 |
| `micro` | 5,868,800 | 4,820,224 | 6 | 256 | 4 (4) | 704 | 512 |
| `small` | 14,162,304 | 12,589,440 | 8 | 384 | 6 (2) | 1024 | 512 |
| **`base` (default)** | **23,995,776** | **22,422,912** | **12** | **384** | **6 (2)** | **1280** | **512** |
| `medium` | 37,499,392 | 35,402,240 | 12 | 512 | 8 (4) | 1408 | 1024 |

`base` (24.0M parameters, deep-and-thin 12-layer 3:1 GQA design) is the trained default (`checkpoints/ikelly-base/best.pt` and `checkpoints/ikelly-chat/best.pt`).

## How it works

### Architecture (`ikelly/model.py`)

A Llama-style decoder-only transformer:

- **Token embedding** (tied with the output head) + **RMSNorm** (`float32` accumulation)
- **Rotary position embeddings (RoPE)** — half-split rotation applied to Q and K
- **Causal self-attention** via `F.scaled_dot_product_attention` with native **grouped-query attention** (`enable_gqa=True` when supported, automatic fallback otherwise) and an optional **KV cache** (chunked prefill and single-token steps both supported)
- **SwiGLU** feed-forward network (`down_proj(silu(gate_proj(x)) * up_proj(x))`)
- Pre-norm residual blocks, final RMSNorm, tied linear LM head
- GPT-2-style init ($\sigma = 0.02$) with residual output projections (`o_proj`, `down_proj`) scaled by $1/\sqrt{2 \cdot n_{\text{layers}}}$

### Tokenizer (`ikelly/tokenizer.py`)

- Byte-level BPE trained **from scratch**: ids `0..255` are raw bytes (any UTF-8 text is 100% lossless), then 3,836 learned merges, then 4 special tokens (total vocab `4096`).
- Special tokens: `<|endoftext|>`, `<|system|>`, `<|user|>`, `<|assistant|>`.
- Unicode-aware pre-tokenization: full Unicode letter runs (`¡Hola!`, `héllo` stay whole words), case-insensitive contractions (`don't`, `DON'T`), and **single-digit splitting** (`0..9`) for consistent place-value arithmetic tokens.
- Training the tokenizer on a 25 MB sample takes ~0.8 s; tokenizing the full 120 MB corpus (`30.14M` tokens) takes ~7.3 s (~3.98 chars/token).

### Pretraining (`ikelly/train.py`, `ikelly/data.py`)

- Next-token prediction across the **full 512-token model context window** (`block_size` automatically matches `model_cfg.max_seq_len`) on `29.54M` unique training tokens (`603k` held-out validation tokens).
- `bfloat16` mixed precision (`torch.autocast`) on MPS/CUDA with `float32` master weights and `float32` cross-entropy loss.
- AdamW ($\beta = 0.9/0.95$, weight decay `0.1` on 2D+ non-embedding weights), linear warmup + cosine decay, grad clipping at `1.0`.

### Chat fine-tuning (`ikelly/sft.py`, `scripts/make_chat_data.py`)

- Chat markup (see `ikelly/chat_template.py`):

  ```
  <|system|>You are IKELLY, a small, friendly AI assistant built from scratch...<|endoftext|>
  <|user|>Hello!<|endoftext|>
  <|assistant|>Hello! I'm IKELLY. How can I help you today?<|endoftext|>
  <|assistant|>            <- generation prompt
  ```

- **1,212 unique synthetic chat examples** stored without duplication in `data/chat/chat.jsonl`: arithmetic across diverse templates (637), stories from TinyStories-train (216), multi-turn memory & follow-ups (134), general Q&A/instructions (130), persona & offline honesty (67), jokes (18), and science/nature facts (10).
- **Zero-leakage stratified train/val split**: `ikelly sft` and `scripts/eval_chat.py` deduplicate and split **unique** conversations by category (`95%` train / `5%` val → **0% train/val overlap**) *before* upsampling training rows (`2,224` effective train rows, `61` strictly unseen unique val rows).
- **Collapsed role-token re-initialization**: during pretraining with tied weights, unused chat tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) receive repulsive LM-head gradients that push them into a `>0.99`-cosine cone; `ikelly sft` detects this and re-initializes them to $\mu_{\text{emb}} + \mathcal{N}(0, \sigma_{\text{emb}}^2)$ so role delimiters separate cleanly (`cos ~ 0.16` after SFT).
- **Per-example normalized masked loss**: cross-entropy is computed only on assistant tokens (`-100` elsewhere) and normalized per example before batch averaging so 130-token stories do not drown out 6-token math or multi-turn answers.

## Training from scratch

One command rebuilds everything end to end:

```bash
./scripts/train_ikelly.sh                  # 24M base preset, 120 MB train slice, 1.2 pretrain epochs, 5 SFT epochs
# or for a fast ~15 min run: PRESET=micro MAX_MB=25 EPOCHS=3 ./scripts/train_ikelly.sh
```

Or step by step:

```bash
uv sync
uv run python scripts/download_data.py --split train --max-mb 120
uv run ikelly tokenize --input data/raw/tinystories_train.txt \
    --out-dir data/processed --vocab-size 4096 --max-chars 25000000

uv run ikelly train --preset base --epochs 1.2 --lr 1e-3 \
    --warmup-ratio 0.04 --eval-interval 150 --save-interval 250

uv run python scripts/make_chat_data.py
uv run ikelly sft --base checkpoints/ikelly-base/best.pt \
    --data data/chat/chat.jsonl --epochs 5 --lr 4e-4 --block-size 512
uv run python scripts/eval_chat.py                          # zero-leakage held-out + OOD evaluation
```

## Results

### Pretraining (`ikelly-base`, 24.0M params)

Run on an Apple M1 Pro (16 GB) via MPS (`bfloat16` autocast):

| Setting | Value |
|---|---|
| Parameters | 23,995,776 (22,422,912 non-embedding) — 12 layers, d_model 384, 6 query / 2 KV heads (3:1 GQA), d_ff 1280, context 512 |
| Corpus | TinyStories train slice (story-aligned), 120.1 MB → 30,140,788 unique tokens (vocab 4096) |
| Split | 29,537,973 train / 602,815 val tokens |
| Training | 1.2 epochs · 2,163 steps · batch 32 × 512 tokens (16,384 tokens/step) · 35,438,592 tokens seen |
| Optimizer | AdamW, lr 1e-3, 4% linear warmup then cosine to 1e-4, weight decay 0.1, grad clip 1.0 |
| Best checkpoint | step 2,163 — **val loss 1.5612, perplexity 4.76** (`train loss 1.5065` — minimal 0.055 nat gap) |

Validation loss over training:

| Step | 150 | 300 | 600 | 900 | 1,200 | 1,500 | 1,800 | 2,163 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Val loss | 2.9342 | 2.4141 | 2.0288 | 1.8523 | 1.7337 | 1.6533 | 1.5956 | **1.5612** |
| Perplexity | 18.81 | 11.18 | 7.60 | 6.37 | 5.66 | 5.22 | 4.93 | **4.76** |

Context-position perplexity across the full 512-token window (`ikelly-base`): `ppl 4.60` (`pos 64..128`), `4.42` (`pos 128..256`), `4.65` (`pos 320..448`), and **`4.54` (`pos 448..512`)** — zero degradation at the end of the context window.

Base model sample (`uv run ikelly generate "Once upon a time" --max-new-tokens 110 --seed 7 --temperature 0.8`):

> Once upon a time, there was a boy named Tim. He loved to draw with his blocks. One day, he found a big piece of paper in the kitchen. He thought it would be fun to draw a bird!"
> Tim's mom saw him and said, "No, Tim! That is not good for drawing. It is not good to play with." But Tim didn't listen. He decided to draw a big sun instead of the paper.
> As Tim drew the next day, something unexpected happened. The sky turned dark and it started to rain.

### Chat fine-tuning (`ikelly-chat`, 24.0M params)

Supervised fine-tuning from `checkpoints/ikelly-base/best.pt` on `data/chat/chat.jsonl` (strictly 0% train/val overlap):

| Setting | Value |
|---|---|
| Data | 1,212 unique examples → 1,151 unique train (`2,224` rows after train-only upsampling) / 61 unique held-out val (`0` overlap) |
| Training | 5 epochs · 695 steps · batch 16 · max sequence 512 tokens · lr 4e-4 · per-example normalized masked loss |
| Time | 255.5 s (~4.3 min) on MPS (`bfloat16`) |
| Best checkpoint | epoch 4 (step 556) — **per-example val loss 0.7463 (ppl 2.11)** |

Per-example validation loss by epoch: `6.8820` (base model before SFT) → `0.8838` (epoch 1) → `0.7961` (epoch 2) → `0.7683` (epoch 3) → **`0.7463` (epoch 4, `best.pt`)** → `0.7677` (epoch 5).

Zero-leakage held-out accuracy (`uv run python scripts/eval_chat.py`, greedy decoding on the 61 unseen unique validation conversations):
- **General Q&A / instructions**: `67%` exact match
- **Persona**: `67%` intent match
- **Multi-turn memory & follow-ups**: `57%` exact match (`10/10 = 100%` on the 10-name recall benchmark including multi-token names like `Ibrahim`, `Chloe`, `David`, `Nora`)
- **Held-out arithmetic (unseen `(a, b)` pairs/templates up to 20)**: `38%` exact match
- **Overall non-story zero-leakage accuracy**: `44%` (stories write fresh stories rather than reproducing held-out ones verbatim)

Example chat outputs (greedy / `temperature 0.7`):

| User | IKELLY |
|---|---|
| Hello! | Hello! I'm IKELLY. How can I help you today? |
| Who made you? | I was built from scratch by Ibrahim as a small PyTorch language model. |
| Say hello in Spanish. | ¡Hola! |
| Tell me a joke. | Why did the chicken cross the road? To get to the other side! |
| What is the weather today? | I can't check live information because I run completely offline on your computer without internet access. |

Multi-turn memory:

```
user: Hi! My name is Ibrahim.
ikelly: Hello Ibrahim! Nice to meet you.
user: What is my name?
ikelly: Your name is Ibrahim.
```

**What it still gets wrong.** Under strict zero-leakage testing (where evaluated arithmetic pairs and novel rare multi-subword names never appear in training), a 24M model trained on ~1,200 chat examples gets ~40% of unseen arithmetic combinations right and can mis-copy rare out-of-vocabulary multi-token names (e.g., `Freya` → `Frya`). Scaling the SFT set to 10k+ diverse instruction/scratchpad examples or scaling to `medium` (37.5M+) on the full 500M-token TinyStories + FineWeb-Edu mix are natural next steps.

## Project layout

```
IKELLY/
├── ikelly/
│   ├── config.py         # ModelConfig + size presets (nano, micro, small, base, medium)
│   ├── model.py          # transformer: RMSNorm, RoPE, native GQA attention, SwiGLU, KV cache
│   ├── tokenizer.py      # Unicode + single-digit byte-level BPE from scratch
│   ├── data.py           # corpus tokenization + memmapped TokenDataset
│   ├── train.py          # mixed-precision pretraining loop (AdamW, cosine LR, full context)
│   ├── sft.py            # zero-leakage per-example masked SFT + role-token re-init
│   ├── generate.py       # sampling: temp, top-k, top-p, gen-only rep penalty, cancellation
│   ├── chat_template.py  # chat markup + SFT example builder
│   ├── chat.py           # ChatSession + terminal REPL
│   ├── server.py         # stdlib HTTP server: web UI + JSON/SSE API with instant abort
│   ├── checkpoint.py     # save/load self-contained checkpoints + AMP helpers
│   ├── cli.py            # `ikelly` command line interface
│   └── web/index.html    # single-file chat UI (vanilla JS/CSS, no dependencies)
├── scripts/
│   ├── download_data.py  # stream story-aligned TinyStories train slices (or valid split)
│   ├── make_chat_data.py # build unique zero-leakage SFT dataset (1,212 unique rows)
│   ├── eval_chat.py      # zero-leakage held-out + unseen OOD chat evaluation
│   └── train_ikelly.sh   # full pipeline
├── tests/                # pytest suite (32 tests)
├── data/
│   ├── raw/              # gitignored: TinyStories text downloads
│   ├── processed/        # gitignored: tokens.bin, meta.json
│   └── chat/chat.jsonl   # tracked: unique chat SFT rows with repeat metadata
└── checkpoints/          # gitignored: ikelly-base/, ikelly-chat/, ikelly-micro/
```

## CLI reference

| Command | What it does |
|---|---|
| `ikelly tokenize --input FILE` | Train a BPE tokenizer on `FILE` and write `data/tokenizer.json` + tokenized `tokens.bin` |
| `ikelly train --preset base --epochs 1.2` | Pretrain from scratch at full model context; writes `checkpoints/ikelly-<preset>/{best,last}.pt` |
| `ikelly sft --base CKPT --data JSONL` | Zero-leakage chat fine-tune; writes `checkpoints/ikelly-chat/{best,last}.pt` |
| `ikelly generate "prompt"` | Sample a continuation (defaults to best base pretrained checkpoint) |
| `ikelly chat` | Terminal chat REPL (`/reset`, `/system`, `/temp`, `/maxtokens`, `/history`, `/quit`) |
| `ikelly serve --port 8000` | Local web UI and HTTP/SSE API |
| `ikelly info` | Print architecture, parameter count, tokenizer and training metadata |

Every command accepts `--device {auto,mps,cuda,cpu}` and `--checkpoint/-c`; `train` and `sft` also accept `--dtype {auto,bfloat16,float16,float32}`.

## HTTP API

`ikelly serve` exposes:

- `GET /api/info` → model metadata (parameters, layers, context, device, ...)
- `POST /api/chat` with `{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "Hello!"}], "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 220, "stream": true}` (disconnecting an SSE client immediately cancels in-flight GPU generation).

## Tests

```bash
uv run pytest                              # 32 tests
uv run python scripts/eval_chat.py         # zero-leakage held-out + unseen OOD check
```
