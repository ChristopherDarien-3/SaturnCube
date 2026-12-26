import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import saturncube as sc
from saturncube.attention import (LinearAttention, MultiHeadAttention, TransformerCore, TransformerLayer, make_cached_mask,
                                 make_mask, sinusoid)
from saturncube.sequence import SeqNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def original_causal(m, x):
    """The implementation before 0.8.2, verbatim: materialises (batch, heads, T, head, head)."""
    B, T, _ = x.shape
    split = lambda t: t.view(B, T, m.h, m.dh).transpose(1, 2)
    q, k, v = (split(f(x)) for f in (m.q, m.k, m.v))
    q, k = F.elu(q) + 1, F.elu(k) + 1
    S = torch.cumsum(torch.einsum("bhtd,bhte->bhtde", k, v), dim=2)
    z = torch.cumsum(k, dim=2)
    y = torch.einsum("bhtd,bhtde->bhte", q, S) / (torch.einsum("bhtd,bhtd->bht", q, z)[..., None] + 1e-6)
    return m.o(y.transpose(1, 2).reshape(B, T, -1))


def original_noncausal(m, x):
    B, T, _ = x.shape
    split = lambda t: t.view(B, T, m.h, m.dh).transpose(1, 2)
    q, k, v = (split(f(x)) for f in (m.q, m.k, m.v))
    q, k = F.elu(q) + 1, F.elu(k) + 1
    y = torch.einsum("bhtd,bhde->bhte", q, torch.einsum("bhtd,bhte->bhde", k, v))
    y = y / (torch.einsum("bhtd,bhd->bht", q, k.sum(2))[..., None] + 1e-6)
    return m.o(y.transpose(1, 2).reshape(B, T, -1))


# ------------------------------------------------------------------- equivalence with the old code ---
@pytest.mark.parametrize("chunk", [1, 3, 7, 64, 1000])
def test_chunked_causal_linear_attention_matches_the_original_outputs_and_gradients(chunk):
    torch.manual_seed(0)
    m = LinearAttention(32, 4, causal=True, chunk=chunk)
    x = torch.randn(3, 50, 32, requires_grad=True)
    y_new = m(x)
    g_new = torch.autograd.grad(y_new.pow(2).sum(), [x] + list(m.parameters()))
    y_old = original_causal(m, x)
    g_old = torch.autograd.grad(y_old.pow(2).sum(), [x] + list(m.parameters()))
    assert torch.allclose(y_new, y_old, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-4, rtol=1e-4) for a, b in zip(g_new, g_old))


def test_non_causal_linear_attention_is_unchanged():
    torch.manual_seed(1)
    m = LinearAttention(32, 4, causal=False)
    x = torch.randn(2, 20, 32)
    assert torch.allclose(m(x), original_noncausal(m, x), atol=1e-6)


def test_the_output_does_not_depend_on_the_chunk_size_and_is_causal():
    torch.manual_seed(2)
    a, b = LinearAttention(32, 4, causal=True, chunk=5), LinearAttention(32, 4, causal=True, chunk=64)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 40, 32)
    assert torch.allclose(a(x), b(x), atol=1e-5)
    x2 = x.clone()
    x2[:, 25:] += torch.randn(2, 15, 32)
    assert torch.allclose(a(x)[:, :25], a(x2)[:, :25], atol=1e-6)              # later steps do not change earlier outputs


# ------------------------------------------------------------------------------------ state API ---
def test_processing_a_sequence_in_pieces_with_a_state_equals_processing_it_whole():
    torch.manual_seed(3)
    m = LinearAttention(32, 4, causal=True, chunk=8)
    x = torch.randn(2, 37, 32)
    whole = m(x)
    state, pieces = None, []
    for lo, hi in [(0, 10), (10, 11), (11, 30), (30, 37)]:
        out, state = m.forward(x[:, lo:hi], state=state, return_state=True)
        pieces.append(out)
    assert torch.allclose(torch.cat(pieces, 1), whole, atol=1e-5)
    S, z = state
    assert S.shape == (2, 4, 8, 8) and z.shape == (2, 4, 8)


def test_step_processes_one_token_at_a_time_like_the_whole_sequence():
    torch.manual_seed(4)
    m = LinearAttention(16, 2, causal=True)
    x = torch.randn(1, 12, 16)
    state, outs = m.init_state(1), []
    for t in range(12):
        out, state = m.step(x[:, t:t + 1], state)
        outs.append(out)
    assert torch.allclose(torch.cat(outs, 1), m(x), atol=1e-5)


def test_a_state_needs_causal_attention():
    with pytest.raises(ValueError, match="only defined for causal linear attention"):
        LinearAttention(16, 2, causal=False)(torch.randn(1, 4, 16), return_state=True)
    with pytest.raises(ValueError, match="only available for causal attention"):
        TransformerLayer(16, 2, attention="full", causal=False)(torch.randn(1, 4, 16), return_state=True)
    with pytest.raises(ValueError, match="chunk must be at least 1"):
        LinearAttention(16, 2, causal=True, chunk=0)


def test_a_transformer_core_streams_with_continuing_positions():
    torch.manual_seed(5)
    core = TransformerCore(16, n_layers=2, n_heads=2, attention="linear", causal=True)
    x = torch.randn(2, 30, 16)
    whole = core(x)
    state, outs = None, []
    for lo, hi in [(0, 12), (12, 13), (13, 30)]:
        y, state = core.stream(x[:, lo:hi], state)
        outs.append(y)
    assert torch.allclose(torch.cat(outs, 1), whole, atol=1e-5) and state["pos"] == 30


def test_a_causal_stack_streams_and_a_non_causal_one_does_not():
    for core in (TransformerCore(16, 1, 2, attention="linear", causal=True),
                 TransformerCore(16, 1, 2, attention="full", causal=True),
                 TransformerCore(16, 1, 2, attention="local", window=2, causal=True),
                 TransformerCore(16, 1, 2, attention="sparse", window=2, stride=3, causal=True)):
        assert core.supports_stream, core.attention
    core = TransformerCore(16, 1, 2, attention="linear", causal=False)
    assert not core.supports_stream
    with pytest.raises(ValueError, match="streaming needs causal attention"):
        core.stream(torch.randn(1, 3, 16))


@pytest.mark.parametrize("kw", [{"attention": "full"}, {"attention": "local", "window": 2}, {"attention": "sparse", "window": 2, "stride": 3}])
def test_a_softmax_transformer_streams_with_a_kv_cache_to_the_same_output(kw):
    """The cached path keeps the old keys and values and gives exactly what a full forward pass gives."""
    torch.manual_seed(9)
    core = TransformerCore(16, n_layers=2, n_heads=2, causal=True, **kw)
    x = torch.randn(2, 20, 16)
    whole = core(x)
    state, outs = None, []
    for lo, hi in [(0, 7), (7, 8), (8, 20)]:
        y, state = core.stream(x[:, lo:hi], state)
        outs.append(y)
    assert torch.allclose(torch.cat(outs, 1), whole, atol=1e-5) and state["pos"] == 20
    k, v = state["layers"][0]
    assert k.shape == v.shape == (2, 2, 20, 8)                      # one cached key and value per position and head


def test_the_cached_mask_is_the_lower_right_corner_of_the_full_mask():
    for kw in ({}, {"window": 2}, {"window": 2, "stride": 3}):
        full = make_mask(10, causal=True, window=kw.get("window"), stride=kw.get("stride"))
        part = make_cached_mask(4, 6, kw.get("window"), kw.get("stride"))
        assert torch.equal(part, full[6:10])


def test_a_sequence_net_streams_to_the_same_logits_as_a_full_pass():
    torch.manual_seed(6)
    core = TransformerCore(16, 2, 2, attention="linear", causal=True)
    net = SeqNet(core, 1, 16, 11, "all", vocab_size=11)
    tokens = torch.randint(0, 11, (2, 20))
    whole = net(tokens)
    a, state = net.forward_stream(tokens[:, :7])
    b, state = net.forward_stream(tokens[:, 7:], state)
    assert torch.allclose(torch.cat([a, b], 1), whole, atol=1e-5)


# ---------------------------------------------------------------------------------- memory ---
def test_causal_linear_attention_no_longer_materialises_a_per_position_outer_product():
    """Before 0.8.2 this used about 1,090 MB at T=2048 (batch 2, width 256, 4 heads); now about 110 MB. Measured in a fresh process."""
    code = ("import resource, sys, torch\n"
            "from saturncube.attention import LinearAttention\n"
            "torch.manual_seed(0)\n"
            "unit = 2**20 if sys.platform == 'darwin' else 1024  # ru_maxrss is bytes on macOS, KB on Linux\n"
            "m = LinearAttention(256, 4, causal=True)\n"
            "x = torch.randn(2, 2048, 256, requires_grad=True)\n"
            "base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit\n"
            "m(x).sum().backward()\n"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit - base)\n")
    if sys.platform == "win32":
        pytest.skip("no resource module")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=180)
    assert r.returncode == 0, r.stderr[-500:]
    assert float(r.stdout.strip().splitlines()[-1]) < 400.0


# -------------------------------------------------------------------------------- masks, causal ---
def test_causal_linear_attention_runs_at_32k_steps():
    """Beyond the old 8,192-step check: forward and backward stay finite at 32,768 (about 2 s, width 32, 4 heads, CPU)."""
    torch.manual_seed(10)
    m = LinearAttention(32, 4, causal=True)
    x = torch.randn(1, 32768, 32, requires_grad=True)
    y = m(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()


def test_make_mask_uses_true_for_may_attend_and_is_cached():
    m = make_mask(5, causal=True)
    assert m.dtype == torch.bool and m.tolist() == [[j <= i for j in range(5)] for i in range(5)]
    assert make_mask(5, causal=True) is m                                   # cached: the same tensor
    assert make_mask(5, causal=False) is not m and make_mask(5, causal=False).all()
    local = make_mask(6, window=1)
    assert local[3, 2] and local[3, 4] and not local[3, 5] and not local[0, 3]
    sparse = make_mask(8, window=0, stride=3)
    assert sparse[6, 3] and sparse[6, 0] and not sparse[6, 5]


def test_make_mask_is_public_and_its_cache_is_bounded():
    assert sc.make_mask is make_mask
    for T in range(2, 120):
        make_mask(T)
    from saturncube.attention import _MASKS
    assert len(_MASKS) <= 64


def test_causal_full_attention_without_a_mask_equals_attention_with_an_explicit_mask():
    torch.manual_seed(7)
    mha = MultiHeadAttention(32, 4)
    x = torch.randn(2, 17, 32)
    explicit = mha(x, mask=make_mask(17, causal=True))
    assert torch.allclose(mha(x, is_causal=True), explicit, atol=1e-6)
    assert not torch.allclose(mha(x), explicit, atol=1e-3)                  # without either, attention is bidirectional
    layer = TransformerLayer(32, 4, attention="full", causal=True)
    ref = layer.attn(layer.ln1(x), mask=make_mask(17, causal=True))
    assert torch.allclose(layer(x), x + ref + layer.ff(layer.ln2(x + ref)), atol=1e-5)


def test_local_and_sparse_layers_still_use_their_masks():
    torch.manual_seed(8)
    layer = TransformerLayer(32, 4, attention="local", window=2, causal=True)
    x = torch.randn(1, 12, 32)
    x2 = x.clone()
    x2[:, 0] += 10.0                                                         # position 0 is outside the window of position 5 and later
    assert torch.allclose(layer(x)[:, 6:], layer(x2)[:, 6:], atol=1e-5)


def test_sinusoid_offset_continues_the_positions():
    full = sinusoid(8, 16, torch.device("cpu"))
    assert torch.allclose(sinusoid(5, 16, torch.device("cpu"), offset=3), full[3:8], atol=1e-6)
    assert sinusoid(4, 16, torch.device("cpu")).shape == (4, 16)
