"""V82-9: the memory-transformer slots persist between calls, and retrieval can be trained (soft weights, learnable keys)."""
import numpy as np
import pytest
import torch
import torch.nn as nn

import saturncube as sc
from saturncube.attention import MemoryCore


def tabular(n=80, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 8, 2)).astype("float32")
    return X, (X[:, :, 0].mean(1) > 0).astype(int)


# ---------------------------------------------------------------------------------- memory ---
def test_memory_carries_between_calls_and_reset_restores_the_learned_slots():
    X, y = tabular()
    m = sc.create("memory_transformer", hidden=8, n_memory=4, epochs=2, seed=0).fit(X, y)
    core = m._module.core
    before = m.predict_proba(X)
    assert core.memory is None
    m.write_memory(X)
    assert core.memory is not None and core.memory.shape == (4, 8)
    after = m.predict_proba(X)
    assert not np.allclose(before, after)
    assert np.array_equal(m.predict_proba(X), after)          # reading the memory does not change it
    m.reset_memory()
    assert core.memory is None and np.allclose(m.predict_proba(X), before)


def test_the_core_reads_a_given_memory_and_returns_the_updated_one():
    torch.manual_seed(0)
    core = MemoryCore(16, n_mem=3, n_layers=1, n_heads=2, causal=True)
    x = torch.randn(2, 5, 16)
    y, mem = core(x, return_memory=True)
    assert y.shape == (2, 5, 16) and mem.shape == (2, 3, 16)
    y2, mem2 = core(x, memory=torch.zeros(3, 16), return_memory=True)
    assert not torch.allclose(y, y2) and mem2.shape == (2, 3, 16)
    with pytest.raises(ValueError, match="memory must have shape"):
        core(x, memory=torch.zeros(2, 16), return_memory=True)


# ------------------------------------------------------------------------------- retrieval ---
def retrieval_data():
    r = np.random.default_rng(0)
    keys, cls = r.normal(size=(30, 8)), r.integers(4, size=30)
    values = np.eye(4)[cls]                                    # the labels live only in the knowledge base
    idx = r.integers(30, size=600)
    X = (keys[idx][:, None, :] + 0.15 * r.normal(size=(600, 6, 8))).astype(np.float32)
    return keys, values, X, cls[idx]


def test_the_knowledge_base_stays_fixed_by_default():
    keys, values, X, y = retrieval_data()
    m = sc.create("retrieval_augmented", knowledge=(keys, values), seed=0).prepare(8, 4, "classification")
    net = m.module
    assert not isinstance(net.keys, nn.Parameter) and not isinstance(net.values, nn.Parameter) and not net.soft


def test_trainable_keys_and_soft_topk_make_retrieval_learnable_and_keep_the_task_learned():
    keys, values, X, y = retrieval_data()
    m = sc.create("retrieval_augmented", knowledge=(keys, values), soft_topk=True, trainable_keys=True,
                  epochs=40, lr=5e-3, seed=0).fit(X[:500], y[:500])
    net = m._module
    assert isinstance(net.keys, nn.Parameter) and net.keys.grad is not None and net.keys.grad.abs().sum() > 0
    assert not np.allclose(net.keys.detach().numpy(), keys, atol=1e-6)          # training moved the knowledge base
    assert m.evaluate(X[500:], y[500:])["accuracy"] > 0.9


def test_trainable_values_also_receive_gradients():
    keys, values, X, y = retrieval_data()
    m = sc.create("retrieval_augmented", knowledge=(keys, values), trainable_values=True, epochs=2, seed=0).fit(X[:100], y[:100])
    assert isinstance(m._module.values, nn.Parameter) and m._module.values.grad.abs().sum() > 0


def test_hard_topk_and_temperature_are_validated():
    keys, values, _, _ = retrieval_data()
    with pytest.raises(ValueError, match="temperature"):
        sc.create("retrieval_augmented", knowledge=(keys, values), temperature=0)
