"""Composed architectures against hand-written PyTorch: outputs, gradients and fit()'s training steps."""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import saturncube as sc


class Residual(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc = nn.Linear(hidden, hidden)

    def forward(self, x):
        return x + torch.tanh(self.fc(x))


def _residual(hidden):
    return Residual(hidden)


def _by_hand(net, x):
    """The stack written out: embed, each block (and its width adapter) in turn, the last step, the head."""
    h = net.embed(x)
    for i, block in enumerate(net.core.blocks):
        h = block(h)
        if str(i) in net.core.adapters:
            h = net.core.adapters[str(i)](h)
    return net.head(h[:, -1])


def _gradients(net, out, y):
    net.zero_grad()
    F.cross_entropy(out, y).backward()
    return {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("name", sc.available_blocks())
def test_every_block_has_the_same_output_and_gradients_when_the_stack_is_written_out(name):
    torch.manual_seed(0)
    net = sc.Architecture([name, _residual], hidden=16, seed=0).build(3, 2).eval()
    x, y = torch.randn(4, 9, 3), torch.tensor([0, 1, 0, 1])
    stacked, written = net(x), _by_hand(net, x)
    torch.testing.assert_close(stacked, written)
    a, b = _gradients(net, stacked, y), _gradients(net, written, y)
    assert a and a.keys() == b.keys()
    for key in a:
        assert torch.isfinite(a[key]).all(), key
        torch.testing.assert_close(a[key], b[key], msg=key)


class HandWritten(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.embed, self.a, self.b = nn.Linear(3, 8), core(8, 8, batch_first=True), Residual(8)
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.b(self.a(self.embed(x))[0])[:, -1])


@pytest.mark.parametrize("name, core", [("rnn", nn.RNN), ("lstm", nn.LSTM), ("gru", nn.GRU)])
def test_fit_takes_the_same_training_steps_as_a_hand_written_loop(name, core):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5, 3)).astype(np.float32)
    y = np.arange(12) % 2
    start = {}

    class Keep(sc.TrainingCallback):
        def on_train_begin(self, model):
            start.update(copy.deepcopy(model.module.state_dict()))

    # one batch holds every row, so the shuffle order cannot change the mean loss
    model = sc.Architecture([name, _residual], hidden=8, seed=0, epochs=3, batch_size=12, lr=0.01, normalize=False,
                            device="cpu")
    model.fit(X, y, callbacks=[Keep()])

    ref = HandWritten(core)
    rename = {"core.blocks.0.rnn.": "a.", "core.blocks.1.": "b."}
    state = {}
    for key, value in start.items():
        for old, new in rename.items():
            key = key.replace(old, new)
        state[key] = value
    ref.load_state_dict(state)
    opt = torch.optim.Adam(ref.parameters(), lr=0.01)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = F.cross_entropy(ref(torch.from_numpy(X)), torch.from_numpy(y))
        loss.backward()
        opt.step()
        losses.append(loss.item())

    np.testing.assert_allclose(model.history_["loss"], losses, rtol=1e-5)
    trained = model.module.state_dict()
    for key, value in ref.state_dict().items():
        for old, new in rename.items():
            key = key.replace(new, old) if key.startswith(new) else key
        torch.testing.assert_close(trained[key], value, rtol=1e-4, atol=1e-6, msg=key)
