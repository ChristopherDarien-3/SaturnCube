"""SaturnCube modules against an independent reference with the same weights. docs/VERIFICATION.md lists what is covered."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import saturncube as sc
from saturncube.attention import LinearAttention, MultiHeadAttention, RMSNorm


@pytest.mark.skipif(not hasattr(nn, "RMSNorm"), reason="this PyTorch has no RMSNorm to compare with")
def test_rmsnorm_matches_torch():
    torch.manual_seed(0)
    ours, ref = RMSNorm(8, eps=1e-6), nn.RMSNorm(8, eps=1e-6)
    with torch.no_grad():
        ours.weight.copy_(torch.randn(8))
        ref.weight.copy_(ours.weight)
    x = torch.randn(2, 5, 8)
    torch.testing.assert_close(ours(x), ref(x))


@pytest.mark.parametrize("causal", [False, True])
def test_multi_head_attention_matches_torch(causal):
    torch.manual_seed(0)
    ours, ref = MultiHeadAttention(16, 4), nn.MultiheadAttention(16, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.q.weight, ours.k.weight, ours.v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.q.bias, ours.k.bias, ours.v.bias]))
        ref.out_proj.weight.copy_(ours.o.weight)
        ref.out_proj.bias.copy_(ours.o.bias)
    x = torch.randn(2, 6, 16)
    mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), 1) if causal else None
    torch.testing.assert_close(ours(x, is_causal=causal), ref(x, x, x, attn_mask=mask, need_weights=False)[0])


@pytest.mark.parametrize("causal", [False, True])
def test_linear_attention_matches_the_direct_quadratic_formula(causal):
    torch.manual_seed(0)
    m = LinearAttention(16, 4, causal=causal, chunk=3)
    x = torch.randn(2, 11, 16)
    q, k, v = (f(x).view(2, 11, 4, 4).transpose(1, 2) for f in (m.q, m.k, m.v))
    scores = (F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-1, -2)
    if causal:
        scores = torch.tril(scores)
    y = (scores / (scores.sum(-1, keepdim=True) + 1e-6)) @ v
    torch.testing.assert_close(m(x), m.o(y.transpose(1, 2).reshape(2, 11, 16)))


def test_a_composed_architecture_matches_the_same_network_written_by_hand():
    torch.manual_seed(0)
    net = sc.Architecture(["lstm", "gru"], hidden=8, seed=0).build(4, 2)
    lstm, gru = nn.LSTM(8, 8, batch_first=True), nn.GRU(8, 8, batch_first=True)
    lstm.load_state_dict(net.core.blocks[0].rnn.state_dict())
    gru.load_state_dict(net.core.blocks[1].rnn.state_dict())
    x = torch.randn(3, 7, 4)
    by_hand = net.head(gru(lstm(net.embed(x))[0])[0][:, -1])
    torch.testing.assert_close(net(x), by_hand)
