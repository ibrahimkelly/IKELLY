import torch

from ikelly.config import ModelConfig
from ikelly.generate import _repetition_penalty, _top_k_filter, _top_p_filter, generate, sample_next_token
from ikelly.model import IKELLY


def make_model() -> IKELLY:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32, d_ff=64, max_seq_len=32)
    return IKELLY(cfg).eval()


def test_top_k_filter() -> None:
    logits = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
    out = _top_k_filter(logits, 2)
    assert torch.isfinite(out).tolist() == [False, True, False, True, False]


def test_top_p_filter_keeps_nucleus() -> None:
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    out = _top_p_filter(logits, 0.75)
    # 0.5 + 0.3 = 0.8 >= 0.75 -> first two tokens kept.
    assert torch.isfinite(out).tolist() == [True, True, False, False]


def test_repetition_penalty() -> None:
    logits = torch.tensor([2.0, 0.5, -2.0, -0.5])
    out = _repetition_penalty(logits, [0, 2], 2.0)
    assert torch.allclose(out, torch.tensor([1.0, 0.5, -4.0, -0.5]))
    assert torch.equal(_repetition_penalty(logits, [0], 1.0), logits)


def test_greedy_is_deterministic() -> None:
    model = make_model()
    idx = torch.tensor([[1, 2, 3]])
    a = generate(model, idx, 10, temperature=0.0)
    b = generate(model, idx, 10, temperature=0.0)
    assert torch.equal(a, b)
    assert a.shape == (1, 13)
    assert a[0, :3].tolist() == [1, 2, 3]


def test_seeded_sampling_reproducible() -> None:
    model = make_model()
    idx = torch.tensor([[1, 2, 3]])
    a = generate(model, idx, 12, temperature=0.9, top_p=0.9, seed=123)
    b = generate(model, idx, 12, temperature=0.9, top_p=0.9, seed=123)
    c = generate(model, idx, 12, temperature=0.9, top_p=0.9, seed=124)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_stop_ids_and_callback() -> None:
    model = make_model()
    idx = torch.tensor([[1, 2, 3]])
    # Force greedy decoding to stop on the token it would generate at step 3.
    full = generate(model, idx, 8, temperature=0.0)[0].tolist()
    stop = full[3]
    seen = []
    out = generate(model, idx, 8, temperature=0.0, stop_ids={stop}, callback=lambda t, b: seen.append(t))
    assert out[0].tolist() == full[: len(seen) + 3]
    assert seen[-1] == stop and stop not in seen[:-1]


def test_context_limit_rolls_over() -> None:
    model = make_model()  # max_seq_len = 32
    idx = torch.randint(0, 64, (1, 30))
    out = generate(model, idx, 10, temperature=0.0)
    # Should not crash when generation exceeds the context window, and preserves all generated tokens.
    assert out.shape == (1, 40)


def test_stop_event_cancels_generation() -> None:
    import threading

    model = make_model()
    idx = torch.tensor([[1, 2, 3]])
    ev = threading.Event()
    seen: list[int] = []

    def _cb(tok: int, _row: int) -> None:
        seen.append(tok)
        if len(seen) == 2:
            ev.set()

    out = generate(model, idx, 20, temperature=0.0, callback=_cb, stop_event=ev)
    assert len(seen) == 2
    assert out.shape == (1, 5)


def test_batch_generation() -> None:
    model = make_model()
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = generate(model, idx, 5, temperature=0.8, seed=7)
    assert out.shape == (2, 8)
    assert out[0, :3].tolist() == [1, 2, 3] and out[1, :3].tolist() == [4, 5, 6]


def test_sample_next_token_greedy() -> None:
    logits = torch.tensor([0.1, 3.0, 0.2])
    assert sample_next_token(logits, temperature=0.0) == 1
