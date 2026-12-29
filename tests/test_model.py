import torch

from ikelly.config import PRESETS, ModelConfig
from ikelly.model import IKELLY


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=128, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32, d_ff=64, max_seq_len=32)
    base.update(kw)
    return ModelConfig(**base)


def test_config_validation() -> None:
    for bad in (
        dict(n_heads=3, d_model=32),  # d_model not divisible by n_heads
        dict(n_heads=4, n_kv_heads=3),  # n_heads not divisible by n_kv_heads
    ):
        try:
            tiny_cfg(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_presets_valid_and_sized() -> None:
    sizes = {}
    for name in PRESETS:
        cfg = ModelConfig.from_preset(name)
        model = IKELLY(cfg)
        n = model.num_parameters()
        assert n > 100_000
        assert model.num_parameters(non_embedding=True) < n
        sizes[name] = n
    assert sizes["nano"] < sizes["micro"] < sizes["small"] < sizes["base"] < sizes["medium"]
    assert sizes["base"] == 23_995_776


def test_find_default_checkpoint_routing(tmp_path) -> None:
    from ikelly.checkpoint import find_default_checkpoint

    (tmp_path / "ikelly-base").mkdir()
    (tmp_path / "ikelly-chat").mkdir()
    (tmp_path / "ikelly-base" / "best.pt").write_bytes(b"base")
    (tmp_path / "ikelly-chat" / "best.pt").write_bytes(b"chat")
    assert find_default_checkpoint(tmp_path, prefer_chat=True).endswith("ikelly-chat/best.pt")
    assert find_default_checkpoint(tmp_path, prefer_chat=False).endswith("ikelly-base/best.pt")


def test_forward_shapes() -> None:
    model = IKELLY(tiny_cfg()).eval()
    idx = torch.randint(0, 128, (2, 10))
    logits, cache = model(idx)
    assert logits.shape == (2, 10, 128)
    assert cache is None
    logits, cache = model(idx, use_cache=True)
    assert logits.shape == (2, 10, 128)
    assert len(cache) == 2
    k, v = cache[0]
    assert k.shape == (2, 2, 10, 8)  # (B, n_kv_heads, T, head_dim)
    assert v.shape == (2, 2, 10, 8)


def test_too_long_sequence_raises() -> None:
    model = IKELLY(tiny_cfg())
    try:
        model(torch.zeros((1, 33), dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for sequence longer than max_seq_len")


def test_causality() -> None:
    torch.manual_seed(0)
    model = IKELLY(tiny_cfg()).eval()
    x = torch.randint(0, 128, (1, 12))
    x2 = x.clone()
    x2[:, 6:] = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:], atol=1e-4)


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(1)
    model = IKELLY(tiny_cfg(n_kv_heads=2)).eval()
    x = torch.randint(0, 128, (2, 14))
    with torch.no_grad():
        full, _ = model(x)

        # Chunked prefill: 6 tokens, then 5 with cache, then 3 with cache.
        l1, cache = model(x[:, :6], use_cache=True)
        assert torch.allclose(l1, full[:, :6], atol=1e-5)
        l2, cache = model(x[:, 6:11], past_kv=cache, use_cache=True)
        assert torch.allclose(l2, full[:, 6:11], atol=1e-5)
        l3, cache = model(x[:, 11:], past_kv=cache, use_cache=True)
        assert torch.allclose(l3, full[:, 11:], atol=1e-5)

        # One-token-at-a-time decoding.
        l1, cache = model(x[:, :1], use_cache=True)
        outs = [l1]
        for t in range(1, 14):
            lt, cache = model(x[:, t : t + 1], past_kv=cache, use_cache=True)
            outs.append(lt)
        stepped = torch.cat(outs, dim=1)
        assert torch.allclose(stepped, full, atol=1e-5)


def test_tied_embeddings_and_init() -> None:
    tied = IKELLY(tiny_cfg(tie_weights=True))
    untied = IKELLY(tiny_cfg(tie_weights=False))
    assert tied.lm_head.weight is tied.tok_emb.weight
    assert untied.lm_head.weight is not untied.tok_emb.weight
    assert untied.num_parameters() - tied.num_parameters() == 128 * 32
