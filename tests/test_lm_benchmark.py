"""sc.benchmark(task='lm'): language-model ablations with the usual seeds, baselines and paired differences."""
import numpy as np
import pytest

import saturncube as sc


def cyclic(n=80, T=12, vocab=6, seed=0):
    start = np.random.default_rng(seed).integers(0, vocab, n)
    return (start[:, None] + np.arange(T)[None, :]) % vocab


def test_lm_benchmark_scores_models_against_the_prior_baselines():
    X = cyclic()
    res = sc.benchmark({"gru": ("gru", {"hidden": 16, "lr": 0.02})}, X, task="lm", seeds=2,
                       lm_kwargs={"max_steps": 40, "batch_size": 16}, show=False)
    assert res.task == "lm" and res.metric == "log_loss"
    assert res.labels == ["gru", "unigram prior", "bigram prior"] and res.baselines == ["unigram prior", "bigram prior"]
    assert np.isfinite(res.scores["gru"]["log_loss"]).all()
    assert np.allclose(res.scores["gru"]["perplexity"], np.exp(res.scores["gru"]["log_loss"]))
    assert res.scores["gru"]["log_loss"].mean() < res.scores["unigram prior"]["log_loss"].mean()
    rows = res.to_rows()
    assert [r["model"] for r in rows][0] == "gru"                     # best first
    table = str(res)
    assert "perplexity" in table and "(baseline)" in table and "lm" in table.splitlines()[0]


def test_the_bigram_baseline_uses_the_training_transitions():
    X = cyclic(60, 10, 5)
    res = sc.benchmark({"gru": ("gru", {"hidden": 8, "lr": 0.02})}, X, task="lm", seeds=1,
                       lm_kwargs={"max_steps": 5}, show=False)
    assert res.scores["bigram prior"]["log_loss"][0] < res.scores["unigram prior"]["log_loss"][0]  # a cycle is predictable from the last token


def test_a_broken_model_is_recorded_and_the_others_run():
    X = cyclic(60)
    res = sc.benchmark({"mlp": "mlp", "gru": ("gru", {"hidden": 8, "lr": 0.02})}, X, task="lm", seeds=1,
                       baselines=False, lm_kwargs={"max_steps": 5}, show=False)
    assert res.errors["mlp"] and "not a language model" in res.errors["mlp"][0][1]
    assert np.isfinite(res.scores["gru"]["log_loss"]).all()


def test_lm_mode_validates_its_input():
    with pytest.raises(ValueError, match="integer token array"):
        sc.benchmark(["gru"], np.zeros((20, 8), dtype=float), task="lm", seeds=1, show=False)
    with pytest.raises(ValueError, match="integer token array"):
        sc.benchmark(["gru"], np.arange(20), task="lm", seeds=1, show=False)
    with pytest.raises(ValueError, match="length >= 2"):
        sc.benchmark(["gru"], np.zeros((20, 1), dtype=int), task="lm", seeds=1, show=False)
    with pytest.raises(ValueError, match="y is not used"):
        sc.benchmark(["gru"], cyclic(), np.zeros(len(cyclic())), task="lm", seeds=1, show=False)
    with pytest.raises(ValueError, match="metric"):
        sc.benchmark(["gru"], cyclic(), task="lm", seeds=1, metric="accuracy", show=False)


@pytest.mark.parametrize("kw", [{"split": "walk_forward", "n_folds": 2, "purge": 1}, {"split": "grouped", "groups": np.repeat(np.arange(8), 10)}])
def test_lm_mode_reuses_the_walk_forward_and_grouped_splits(kw):
    X = cyclic(80)
    res = sc.benchmark({"gru": ("gru", {"hidden": 8, "lr": 0.02})}, X, task="lm", seeds=1,
                       lm_kwargs={"max_steps": 5}, show=False, **kw)
    if kw["split"] == "walk_forward":
        assert res.walk["n_folds"] == 2 and "fold 0" in res.fold_table()
    else:
        assert res.grouped and "group-disjoint" in str(res)


def test_lm_splits_are_reproducible():
    X = cyclic(60)
    a = sc.benchmark({"gru": ("gru", {"hidden": 8, "lr": 0.02})}, X, task="lm", seeds=[3, 7], lm_kwargs={"max_steps": 2}, show=False)
    b = sc.benchmark({"gru": ("gru", {"hidden": 8, "lr": 0.02})}, X, task="lm", seeds=[3, 7], lm_kwargs={"max_steps": 2}, show=False)
    assert a.seeds == [3, 7] and all(np.array_equal(a.splits[s]["test"], b.splits[s]["test"]) for s in (3, 7))
