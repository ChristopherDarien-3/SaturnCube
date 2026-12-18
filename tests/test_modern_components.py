"""The modern transformer components as options: RoPE / ALiBi, RMSNorm, SwiGLU, tied embeddings.

Defaults are unchanged (sinusoid positions, LayerNorm, GELU, untied embeddings); each option is checked
for its math, for causality, and for agreeing with the KV-cached streaming path.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import saturncube as sc
from saturncube.attention import (RMSNorm, SwiGLU, TransformerCore, alibi_bias, apply_rope, norm_layer)


# ------------------------------------------------------------------------------------ the pieces ---
def test_rms_norm_divides_by_the_root_mean_square_and_scales_per_feature():
    x = torch.randn(4, 6)
    n = RMSNorm(6)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + n.eps)
    assert torch.allclose(n(x), expected, atol=1e-6)
    n.weight.data = torch.arange(1.0, 7.0)
    assert torch.allclose(n(x), expected * torch.arange(1.0, 7.0), atol=1e-6)
    assert isinstance(norm_layer("layernorm", 6), torch.nn.LayerNorm) and isinstance(norm_layer("rmsnorm", 6), RMSNorm)
    with pytest.raises(ValueError, match="norm must be"):
        norm_layer("batchnorm", 6)


def test_swiglu_is_silu_of_the_first_half_times_the_second():
    x = torch.randn(3, 8)
    a, b = x.chunk(2, dim=-1)
    assert torch.allclose(SwiGLU()(x), F.silu(a) * b)


def test_rope_makes_a_score_depend_on_the_distance_only():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8)

    def scores(offset):
        return apply_rope(q, offset) @ apply_rope(k, offset).transpose(-1, -2)

    assert torch.allclose(scores(0), scores(5), atol=1e-5)          # shifting both by 5 positions changes nothing
    assert torch.allclose(apply_rope(q[:, :, 3:], 3), apply_rope(q)[:, :, 3:], atol=1e-5)  # position index + offset is absolute
    with pytest.raises(ValueError, match="even head size"):
        apply_rope(torch.randn(1, 1, 2, 5))


def test_alibi_bias_is_non_positive_stronger_with_distance_and_differs_per_head():
    b = alibi_bias(4, 3, torch.device("cpu"))
    assert b.shape == (3, 4, 4) and (b <= 0).all()
    assert b[0, 3, 3] > b[0, 3, 0]                                      # nearer scores higher
    assert not torch.allclose(b[0], b[1])                              # one slope per head
    shifted = alibi_bias(2, 3, torch.device("cpu"), seen=2)
    assert torch.equal(shifted, alibi_bias(4, 3, torch.device("cpu"))[:, 2:, :])  # continued positions, same distances


# ------------------------------------------------------------------------------ core options ---
@pytest.mark.parametrize("opts", [{"pos": "rope"}, {"pos": "alibi"}, {"pos": "none"}, {"norm": "rmsnorm"},
                                 {"ff": "swiglu"}, {"pos": "rope", "norm": "rmsnorm", "ff": "swiglu"}])
def test_core_options_run_and_stay_causal(opts):
    torch.manual_seed(0)
    core = TransformerCore(16, 1, 2, causal=True, **opts)
    x = torch.randn(1, 8, 16)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 16)
    assert torch.allclose(core(x)[:, :5], core(x2)[:, :5], atol=1e-5)


@pytest.mark.parametrize("opts", [{"pos": "rope"}, {"pos": "alibi"}, {"norm": "rmsnorm"}, {"ff": "swiglu"}])
def test_streaming_with_a_cache_matches_the_full_pass_with_the_new_options(opts):
    """The KV cache must line up with RoPE's position offset and ALiBi's distance bias."""
    torch.manual_seed(3)
    core = TransformerCore(16, 2, 2, causal=True, **opts)
    x = torch.randn(2, 15, 16)
    whole = core(x)
    state, outs = None, []
    for lo, hi in [(0, 5), (5, 6), (6, 15)]:
        y, state = core.stream(x[:, lo:hi], state)
        outs.append(y)
    assert torch.allclose(torch.cat(outs, 1), whole, atol=1e-5)


def test_the_defaults_are_still_sinusoid_layernorm_gelu():
    core = TransformerCore(16, 1, 2, causal=True)
    assert core.pos == "sinusoid" and isinstance(core.ln, torch.nn.LayerNorm)
    assert isinstance(core.layers[0].ln1, torch.nn.LayerNorm)
    assert not any(isinstance(m, SwiGLU) for m in core.modules())


@pytest.mark.parametrize("kw,match", [({"pos": "learned"}, "pos must be"), ({"norm": "batch"}, "norm must be"),
                                     ({"ff": "relu"}, "ff must be")])
def test_unknown_component_names_are_refused(kw, match):
    m = sc.create("transformer_encoder", hidden=8, **kw)   # the module is built lazily, so the check happens here
    with pytest.raises(ValueError, match=match):
        m.prepare(2, 2, "classification")


# ----------------------------------------------------------------------------- model options ---
def test_model_options_reach_the_core_and_work_as_architecture_block_options():
    m = sc.create("transformer_decoder", vocab_size=6, hidden=8, pos="rope", norm="rmsnorm", ff="swiglu", seed=0)
    core = m.make_core()
    assert core.pos == "rope" and isinstance(core.ln, RMSNorm) and isinstance(core.layers[0].ff[1], SwiGLU)
    a = sc.Architecture(blocks=[("transformer_decoder", {"pos": "rope", "causal": True})], hidden=8)
    assert a.block_info_[0]["label"] == "transformer_decoder(pos='rope', causal=True)"


def test_a_rope_rmsnorm_swiglu_transformer_trains_and_generates():
    r = np.random.default_rng(0)
    starts = r.integers(0, 6, size=80)
    seqs = (starts[:, None] + np.arange(10)[None, :]) % 6
    m = sc.create("transformer_decoder", vocab_size=6, hidden=16, n_layers=1, pos="rope", norm="rmsnorm", ff="swiglu",
                  epochs=3, seed=0).fit(seqs)
    out = m.generate(seqs[:1, :4], 3)
    assert out.shape == (1, 7) and (out[:, :4] == seqs[:1, :4]).all()


# -------------------------------------------------------------------------- tied embeddings ---
def test_tied_embeddings_share_the_weights_only_when_the_shapes_match():
    tied = sc.create("gru", vocab_size=5, hidden=8, tie_embeddings=True, seed=0).prepare(1, 5, "classification")
    assert tied.module.head.weight is tied.module.embed.weight
    plain = sc.create("gru", vocab_size=5, hidden=8, seed=0).prepare(1, 5, "classification")
    assert plain.module.head.weight is not plain.module.embed.weight
    with pytest.raises(ValueError, match="needs integer tokens"):
        sc.create("gru", hidden=8, tie_embeddings=True).prepare(2, 5, "classification")


def test_a_tied_model_still_trains():
    r = np.random.default_rng(0)
    toks = r.integers(0, 5, size=(60, 9))
    m = sc.create("gru", vocab_size=5, hidden=8, tie_embeddings=True, epochs=2, seed=0)
    m.fit(toks)
    assert m._module.head.weight is m._module.embed.weight
    assert np.isfinite(m.history_["loss"]).all()
