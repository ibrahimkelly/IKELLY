"""End-to-end smoke tests: tokenize -> pretrain -> SFT -> chat generation, on CPU."""

import json

import torch

from ikelly.chat import ChatSession
from ikelly.checkpoint import load_checkpoint
from ikelly.data import tokenize_corpus
from ikelly.sft import SFTConfig, sft
from ikelly.tokenizer import BPETokenizer
from ikelly.train import TrainConfig, train

CORPUS = (
    "Once upon a time there was a little cat. The cat liked to play with a ball. "
    "The dog liked to run in the park. A little girl had a red ball and a happy smile. "
) * 80


def test_end_to_end(tmp_path) -> None:
    torch.manual_seed(0)
    tok = BPETokenizer.train(CORPUS, vocab_size=300, verbose=False)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    raw = tmp_path / "corpus.txt"
    raw.write_text(CORPUS)
    tokenize_corpus(raw, tok, tmp_path / "processed", val_fraction=0.1, verbose=False)

    train_dir = tmp_path / "base"
    result = train(
        TrainConfig(
            preset="nano", data_dir=str(tmp_path / "processed"), tokenizer_path=str(tok_path),
            out_dir=str(train_dir), batch_size=2, block_size=16, grad_accum_steps=2, max_steps=3,
            eval_interval=2, eval_batches=1, save_interval=10, log_interval=1,
            sample_tokens=0, seed=0, device="cpu",
        )
    )
    assert result["steps"] == 3
    assert (train_dir / "best.pt").exists() and (train_dir / "last.pt").exists()

    model, loaded_tok, meta = load_checkpoint(train_dir / "best.pt", device="cpu")
    assert loaded_tok.vocab_size == tok.vocab_size
    assert meta["step"] == 3
    assert model.config.vocab_size == 300

    # Build a tiny chat dataset and run SFT on the pretrained model.
    chat_path = tmp_path / "chat.jsonl"
    with open(chat_path, "w") as fh:
        for i in range(12):
            msgs = [
                {"role": "system", "content": "Be nice."},
                {"role": "user", "content": f"Hello number {i}!"},
                {"role": "assistant", "content": f"Hello! I am IKELLY ({i})."},
            ]
            fh.write(json.dumps({"messages": msgs, "source": "test"}) + "\n")

    sft_dir = tmp_path / "chat"
    sft_result = sft(
        SFTConfig(
            base_checkpoint=str(train_dir / "best.pt"), data_path=str(chat_path), out_dir=str(sft_dir),
            epochs=1.0, batch_size=4, block_size=64, sample_tokens=0, seed=0, device="cpu",
            eval_batch_size=4, log_interval=1
        )
    )
    assert sft_result["steps"] >= 1
    model, tokenizer, meta = load_checkpoint(sft_dir / "best.pt", device="cpu")
    assert meta["extra"]["kind"] == "sft"

    session = ChatSession(model, tokenizer, system="Be nice.", max_new_tokens=8)
    reply = session.reply("Hello number 1!", seed=0)
    assert isinstance(reply, str)
    assert len(session.history) == 2
    session.reset()
    assert session.history == []
