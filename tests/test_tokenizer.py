import pytest

from ikelly.tokenizer import BPETokenizer, DEFAULT_SPECIAL_TOKENS

SAMPLE = (
    "Once upon a time there was a little cat. The cat liked to play in the garden. "
    "Every day the cat ran and jumped and played with a ball. One day the cat saw a dog. "
) * 30


@pytest.fixture(scope="module")
def tokenizer() -> BPETokenizer:
    return BPETokenizer.train(SAMPLE, vocab_size=320, verbose=False)


def test_vocab_size_and_ids(tokenizer: BPETokenizer) -> None:
    assert tokenizer.vocab_size == 320
    assert len(tokenizer.merges) == 320 - 256 - len(DEFAULT_SPECIAL_TOKENS)
    # First merge is a pair of raw bytes; every later merge references valid earlier ids.
    assert all(0 <= a < 256 and 0 <= b < 256 for a, b in tokenizer.merges[:1])
    for i, (a, b) in enumerate(tokenizer.merges):
        assert 0 <= a < 256 + i and 0 <= b < 256 + i
    # The first merge must join the most frequent adjacent byte pair in the sample.
    assert set(tokenizer.merges[0]) <= {ord(c) for c in " aetno"}


def test_roundtrip_ascii(tokenizer: BPETokenizer) -> None:
    text = "Once upon a time, there was a little cat who liked to play."
    ids = tokenizer.encode(text)
    assert all(0 <= i < tokenizer.vocab_size for i in ids)
    assert tokenizer.decode(ids) == text
    # Training text is heavily repetitive, so BPE must actually compress it.
    assert len(ids) < len(text.encode("utf-8"))


def test_roundtrip_unicode(tokenizer: BPETokenizer) -> None:
    for text in [
        "héllo wörld", "日本語のテスト", "emoji 🐱🐶 time",
        "tabs\tand\nnewlines\r\n", "foo_bar_123 __init__", "¡Hola! DON'T don't", "",
    ]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_single_digit_and_contraction_pretokenization() -> None:
    tok = BPETokenizer(merges=[])
    pieces = tok._pat.findall("What is 12 + 34? DON'T ¡Hola! foo_bar")
    assert "".join(pieces) == "What is 12 + 34? DON'T ¡Hola! foo_bar"
    # Digits are isolated individually so multi-digit numbers decompose cleanly.
    assert " 1" in pieces and "2" in pieces and " 3" in pieces and "4" in pieces
    # Case-insensitive contractions stay grouped.
    assert "'T" in pieces
    # Accented/Unicode words stay intact.
    assert "Hola" in pieces


def test_special_tokens(tokenizer: BPETokenizer) -> None:
    text = "<|system|>Be nice.<|endoftext|><|user|>Hi!<|endoftext|><|assistant|>Hello!"
    ids = tokenizer.encode(text)
    assert tokenizer.system_id in ids
    assert tokenizer.user_id in ids
    assert tokenizer.assistant_id in ids
    assert tokenizer.eot_id in ids
    assert tokenizer.decode(ids, skip_special=True) == "Be nice.Hi!Hello!"
    assert tokenizer.decode(ids, skip_special=False) == text
    # Special-token strings are ordinary text when allow_special=False.
    plain = tokenizer.encode("<|endoftext|>", allow_special=False)
    assert tokenizer.eot_id not in plain
    assert tokenizer.decode(plain) == "<|endoftext|>"


def test_save_load(tmp_path, tokenizer: BPETokenizer) -> None:
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.merges == tokenizer.merges
    text = "The little cat ran fast! <|user|>ok<|endoftext|>"
    assert loaded.encode(text) == tokenizer.encode(text)


def test_invalid_vocab_size() -> None:
    with pytest.raises(ValueError):
        BPETokenizer.train(SAMPLE, vocab_size=10, verbose=False)
