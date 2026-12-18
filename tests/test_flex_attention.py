"""The optional FlexAttention path (V82-10): the same numbers as the dense-mask path, and it falls back where it cannot apply."""
import numpy as np
import pytest
import torch

import saturncube as sc
from saturncube.attention import TransformerCore, TransformerLayer, flex_block_mask

pytest.importorskip("torch.nn.attention.flex_attention")


@pytest.mark.parametrize("attention,opts", [("full", {"causal": True}), ("local", {"window": 2}), ("sparse", {"window": 2, "stride": 3})])
def test_flex_matches_the_dense_mask_path(attention, opts):
    torch.manual_seed(0)
    dense = TransformerLayer(16, 2, attention=attention, **opts).eval()
    fast = TransformerLayer(16, 2, attention=attention, flex=True, **opts).eval()
    fast.load_state_dict(dense.state_dict())          # same weights, only the attention implementation differs
    x = torch.randn(2, 12, 16)
    with torch.no_grad():                             # CPU FlexAttention is forward-only in this PyTorch
        assert torch.allclose(fast(x), dense(x), atol=1e-5)


def test_the_block_mask_is_cached_per_pattern():
    assert flex_block_mask(12, causal=True, window=2) is flex_block_mask(12, causal=True, window=2)
    assert flex_block_mask(12, causal=True, window=2) is not flex_block_mask(12, causal=True, window=3)


def test_flex_streaming_falls_back_to_the_kv_cache_and_still_matches_the_full_pass():
    torch.manual_seed(1)
    core = TransformerCore(16, 1, 2, causal=True, flex=True).eval()
    x = torch.randn(1, 10, 16)
    with torch.no_grad():
        whole = core(x)
        state, outs = None, []
        for lo, hi in [(0, 4), (4, 10)]:
            y, state = core.stream(x[:, lo:hi], state)
            outs.append(y)
    assert torch.allclose(torch.cat(outs, 1), whole, atol=1e-5)


def test_the_option_reaches_the_core_and_cpu_training_falls_back_but_runs():
    r = np.random.default_rng(0)
    toks = r.integers(0, 6, size=(30, 8))
    m = sc.create("transformer_decoder", vocab_size=6, hidden=8, n_layers=1, flex=True, epochs=1, seed=0).fit(toks)
    assert m._module.core.layers[0].flex
    assert np.isfinite(m.history_["loss"]).all()
    with torch.no_grad():                             # inference uses the flex path on the same model
        assert m._module(torch.as_tensor(toks)).shape == (30, 8, 6)
