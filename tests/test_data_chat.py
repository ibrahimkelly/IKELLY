import json

import numpy as np
import torch

from kellylm.chat_template import build_prompt_ids, build_sft_example, render_chat
from kellylm.data import TokenDataset, tokenize_corpus
from kellylm.tokenizer import BPETokenizer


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
    from kellylm.sft import load_chat_examples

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
