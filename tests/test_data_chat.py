import json

import numpy as np
import torch

from ikelly.chat_template import build_prompt_ids, build_sft_example, render_chat
from ikelly.data import TokenDataset, tokenize_corpus
from ikelly.tokenizer import BPETokenizer


def test_token_dataset_batching(tmp_path) -> None:
    tokens = np.arange(1000, dtype=np.uint16) % 1000
    tokens.tofile(tmp_path / "tokens.bin")
    (tmp_path / "meta.json").write_text(
        json.dumps({"tokens_file": "tokens.bin", "dtype": "uint16", "num_tokens": 1000, "val_fraction": 0.1})
    )
    train = TokenDataset(tmp_path, block_size=16, split="train")
    val = TokenDataset(tmp_path, block_size=16, split="val")
    assert len(train.data) == 900 and len(val.data) == 100
    gen = torch.Generator().manual_seed(0)
    x, y = train.get_batch(4, device="cpu", generator=gen)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert x.dtype == torch.long
    # Targets are inputs shifted by one position.
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


def test_tokenize_corpus_roundtrip(tmp_path) -> None:
    tok = BPETokenizer.train("hello world hello there " * 50, vocab_size=280, verbose=False)
    text = "hello world\nhello there\n" * 20
    src = tmp_path / "raw.txt"
    src.write_text(text)
    meta = tokenize_corpus(src, tok, tmp_path / "processed", val_fraction=0.1, verbose=False)
    assert meta["num_tokens"] == len(tok.encode(text))
    ds = TokenDataset(tmp_path / "processed", block_size=8, split="train")
    x, _ = ds.get_batch(1)
    assert x.shape == (1, 8)


def test_render_chat_and_prompt_ids() -> None:
    tok = BPETokenizer(merges=[])
    msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]
    rendered = render_chat(msgs, default_system="Be nice.")
    assert rendered == (
        "<|system|>Be nice.<|endoftext|><|user|>Hi<|endoftext|>"
        "<|assistant|>Hello!<|endoftext|><|user|>How are you?<|endoftext|><|assistant|>"
    )
    ids = build_prompt_ids(msgs, tok, default_system="Be nice.")
    assert ids[-1] == tok.assistant_id
    assert tok.encode(rendered) == ids

    # Over-long prompt: oldest turns are dropped, generation prompt is kept.
    trimmed = build_prompt_ids(msgs, tok, default_system="Be nice.", max_tokens=20)
    assert len(trimmed) <= 20
    assert trimmed[-1] == tok.assistant_id


def test_load_chat_examples_upsamples_and_skips(tmp_path) -> None:
    from ikelly.sft import load_chat_examples

    tok = BPETokenizer(merges=[])
    msgs = [
        {"role": "system", "content": "Be nice."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4."},
    ]
    path = tmp_path / "chat.jsonl"
    with open(path, "w") as fh:
        fh.write(json.dumps({"messages": msgs, "source": "math", "repeat": 3}) + "\n")
        # No assistant turn -> nothing to learn, should be skipped.
        fh.write(json.dumps({"messages": msgs[:2], "source": "bad"}) + "\n")
    examples = load_chat_examples(path, tok, max_len=128)
    assert len(examples) == 3
    assert all(source == "math" for _, _, source in examples)
    ids, labels, _ = examples[0]
    assert ids == examples[2][0] and labels == examples[2][1]
    assert any(l != -100 for l in labels)


def test_build_sft_example_masks_non_assistant_tokens() -> None:
    tok = BPETokenizer(merges=[])
    msgs = [
        {"role": "system", "content": "Be nice."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    ids, labels = build_sft_example(msgs, tok)
    assert len(ids) == len(labels)
    # Only assistant content + its trailing eot carry labels.
    assistant_body = tok.encode_ordinary("Hello!") + [tok.eot_id]
    assert labels[-len(assistant_body):] == assistant_body
    assert all(l == -100 for l in labels[: -len(assistant_body)])
    # The token before the first labelled token is the <|assistant|> opener.
    assert ids[len(labels) - len(assistant_body) - 1] == tok.assistant_id

    # Truncation preserves alignment and labels.
    short_ids, short_labels = build_sft_example(msgs, tok, max_len=len(ids) - 2)
    assert len(short_ids) == len(ids) - 2 == len(short_labels)
    assert short_labels == labels[: len(ids) - 2]


def test_zero_leakage_chat_split_and_role_reinit(tmp_path) -> None:
    import torch.nn.functional as F
    from ikelly.config import ModelConfig
    from ikelly.model import IKELLY
    from ikelly.server import _sanitize_messages
    from ikelly.sft import load_and_split_chat_examples, reinit_collapsed_special_tokens

    tok = BPETokenizer(merges=[])
    path = tmp_path / "chat.jsonl"
    with open(path, "w") as fh:
        for i in range(30):
            msgs = [
                {"role": "system", "content": "Be nice."},
                {"role": "user", "content": f"Question {i}?"},
                {"role": "assistant", "content": f"Answer {i}."},
            ]
            # Write both repeat metadata and an explicit duplicate row to verify deduplication.
            fh.write(json.dumps({"messages": msgs, "source": "math", "repeat": 3}) + "\n")
            fh.write(json.dumps({"messages": msgs, "source": "math", "repeat": 1}) + "\n")

    train_ex, val_ex, n_unique = load_and_split_chat_examples(path, tok, max_len=128, val_fraction=0.1, seed=42)
    assert n_unique == 30
    assert len(val_ex) == 3
    # Remaining 27 unique rows each have total repeat=4 -> 108 train examples, with 0 overlap!
    assert len(train_ex) == 27 * 4
    train_ids_set = {tuple(ids) for ids, _, _ in train_ex}
    val_ids_set = {tuple(ids) for ids, _, _ in val_ex}
    assert train_ids_set.isdisjoint(val_ids_set)

    # Simulate collapsed pretraining role embeddings (cosine ~ 1.0) and verify un-collapsing.
    cfg = ModelConfig(vocab_size=tok.vocab_size, n_layers=2, n_heads=2, n_kv_heads=2, d_model=32, d_ff=64, max_seq_len=64)
    model = IKELLY(cfg)
    role_ids = [tok.system_id, tok.user_id, tok.assistant_id]
    with torch.no_grad():
        collapsed_dir = torch.ones(32) * 0.4
        for rid in role_ids:
            model.tok_emb.weight[rid].copy_(collapsed_dir)
    reset = reinit_collapsed_special_tokens(model, tok, seed=7)
    assert reset == ["<|system|>", "<|user|>", "<|assistant|>"]
    s, u, a = (model.tok_emb.weight[rid].detach() for rid in role_ids)
    assert float(F.cosine_similarity(s, u, dim=0).item()) < 0.7
    # Calling a second time is a no-op since they are no longer collapsed.
    assert reinit_collapsed_special_tokens(model, tok, seed=7) == []

    # Server message sanitizer preserves custom system prompt at index 0.
    clean = _sanitize_messages([
        {"role": "system", "content": "Custom persona."},
        {"role": "user", "content": "Hi!"},
    ])
    assert clean == [{"role": "system", "content": "Custom persona."}, {"role": "user", "content": "Hi!"}]
