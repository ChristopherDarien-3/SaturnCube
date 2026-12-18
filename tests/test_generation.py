import numpy as np
import pytest
import torch

import saturncube as sc
from saturncube.sequence import SequenceModel


def cyclic(n=120, T=14, vocab=5, seed=0):
    """Sequences that count 0,1,2,3,4,0,1,... from a random start, so a good model continues the cycle exactly."""
    r = np.random.default_rng(seed)
    start = r.integers(0, vocab, n)
    return (start[:, None] + np.arange(T)[None, :]) % vocab


@pytest.fixture(scope="module")
def counter():
    return sc.create("gru", vocab_size=5, hidden=24, epochs=60, seed=0, lr=0.02).fit(cyclic())


def greedy_reference(model, prompt, n_new):
    """The generation loop as it was before 0.8.2 (greedy, whole prefix every step)."""
    toks = model._as_x(prompt)
    for _ in range(n_new):
        out = model._outputs(model._norm(toks))[:, -1].argmax(-1).cpu().numpy()
        toks = np.concatenate([toks, model.classes_[out][:, None]], axis=1)
    return toks


# ------------------------------------------------------------------------------------- greedy ---
def test_the_default_is_still_greedy_and_unchanged(counter):
    prompt = np.array([[0, 1, 2], [3, 4, 0]])
    out = counter.generate(prompt, 6)
    assert np.array_equal(out, greedy_reference(counter, prompt, 6))
    assert out.tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3], [3, 4, 0, 1, 2, 3, 4, 0, 1]]        # the model learned the cycle


# ------------------------------------------------------------------------------- sampling math ---
def pick(logits, **kw):
    gen = torch.Generator().manual_seed(0)
    args = dict(temperature=1.0, top_k=None, top_p=None)
    args.update(kw)
    return SequenceModel._pick(torch.tensor(logits, dtype=torch.float32), args["temperature"], args["top_k"], args["top_p"], gen)


def test_temperature_zero_is_argmax_and_ignores_the_filters():
    assert pick([[0.1, 3.0, 0.2]], temperature=0.0, top_k=2, top_p=0.1).tolist() == [1]


def test_sampling_follows_the_temperature_scaled_softmax():
    logits = torch.tensor([[0.0, float(np.log(3.0))]]).repeat(4000, 1)           # P(token 1) = 0.75 at temperature 1
    draws = pick(logits.tolist(), temperature=1.0)
    assert abs(draws.mean() - 0.75) < 0.03
    sharper = pick(logits.tolist(), temperature=0.25)                               # P(token 1) = 3^4 / (1 + 3^4) = 0.988
    assert sharper.mean() > 0.95


def test_top_k_never_samples_outside_the_k_most_likely_tokens():
    draws = pick([[0.0, 5.0, 4.0, -1.0]] * 3000, top_k=2)
    assert set(draws.tolist()) == {1, 2}
    assert set(pick([[0.0, 5.0, 4.0, -1.0]] * 200, top_k=1).tolist()) == {1}


def test_top_p_keeps_the_smallest_set_whose_probability_reaches_p():
    probs = np.array([[0.6, 0.3, 0.1]])
    logits = np.log(probs).tolist() * 2000
    assert set(pick(logits, top_p=0.5).tolist()) == {0}                              # 0.6 already exceeds 0.5
    assert set(pick(logits, top_p=0.7).tolist()) == {0, 1}                           # 0.6 + 0.3 reaches 0.7
    assert set(pick(logits, top_p=0.95).tolist()) == {0, 1, 2}
    assert set(pick(logits, top_p=1.0).tolist()) == {0, 1, 2}


def test_top_k_and_top_p_combine_by_applying_both():
    draws = pick([list(np.log([0.5, 0.3, 0.15, 0.05]))] * 2000, top_k=3, top_p=0.7)
    assert set(draws.tolist()) == {0, 1}


# ---------------------------------------------------------------------------- reproducibility ---
def test_a_seed_makes_sampling_repeatable_and_different_seeds_differ(counter):
    prompt = np.array([[0, 1]] * 4)
    a = counter.generate(prompt, 10, temperature=2.0, seed=7)
    b = counter.generate(prompt, 10, temperature=2.0, seed=7)
    c = counter.generate(prompt, 10, temperature=2.0, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_sampling_with_low_temperature_or_top_k_one_matches_greedy(counter):
    prompt = np.array([[0, 1, 2], [4, 0, 1]])
    greedy = counter.generate(prompt, 5)
    assert np.array_equal(counter.generate(prompt, 5, temperature=0.01, seed=1), greedy)
    assert np.array_equal(counter.generate(prompt, 5, temperature=5.0, top_k=1, seed=1), greedy)


# ------------------------------------------------------------------------------------- stopping ---
def test_a_stop_token_ends_a_sequence_and_the_rest_is_padded(counter):
    out = counter.generate(np.array([[0, 1], [2, 3]]), 8, stop_ids=[4], pad_id=9)
    # row 0 continues 2, 3, 4 (stop); row 1 produces 4 at once and is then padded until row 0 is done
    assert out.tolist() == [[0, 1, 2, 3, 4], [2, 3, 4, 9, 9]]


def test_without_a_pad_id_finished_rows_repeat_their_stop_token_and_all_finished_ends_early(counter):
    out = counter.generate(np.array([[0, 1], [2, 3]]), 8, stop_ids=[4])
    assert out.tolist() == [[0, 1, 2, 3, 4], [2, 3, 4, 4, 4]]
    short = counter.generate(np.array([[2, 3]]), 8, stop_ids=[4])
    assert short.tolist() == [[2, 3, 4]]


def test_generation_runs_to_n_new_when_no_stop_token_appears(counter):
    assert counter.generate(np.array([[0, 1]]), 6, stop_ids=[99]).shape == (1, 8)


# ----------------------------------------------------------------------------------------- cache ---
def streamable(core):
    return getattr(core, "recurrent", False) or getattr(core, "supports_stream", False)


@pytest.mark.parametrize("name,kw", [("rnn", {}), ("lstm", {}), ("gru", {}), ("ctrnn", {}),
                                     ("linear_attention", {"causal": True, "n_layers": 2}),
                                     ("transformer_decoder", {}), ("local_attention", {"causal": True}),
                                     ("multi_query", {"causal": True, "n_layers": 2}),
                                     ("transformer_decoder", {"pos": "rope"}), ("transformer_decoder", {"pos": "alibi"})])
def test_cached_generation_gives_the_same_tokens_as_recomputing_the_prefix(name, kw):
    model = sc.create(name, vocab_size=7, hidden=16, epochs=3, seed=0, **kw).fit(cyclic(60, 12, 7))
    assert streamable(model._module.core)
    prompt = np.array([[0, 1, 2], [3, 4, 5], [6, 0, 1]])
    assert np.array_equal(model.generate(prompt, 8, use_cache=True), model.generate(prompt, 8))
    assert np.array_equal(model.generate(prompt, 8, temperature=1.0, seed=3, use_cache=True), model.generate(prompt, 8, temperature=1.0, seed=3))


def test_cached_generation_also_honours_stop_tokens(counter):
    prompt = np.array([[0, 1], [2, 3]])
    assert np.array_equal(counter.generate(prompt, 8, stop_ids=[4], use_cache=True), counter.generate(prompt, 8, stop_ids=[4]))


@pytest.mark.parametrize("name,kw", [("transformer_decoder", {}), ("local_attention", {"causal": True}), ("tcn", {}), ("mamba", {})])
def test_models_that_cannot_stream_refuse_use_cache_instead_of_ignoring_it(name, kw):
    model = sc.create(name, vocab_size=6, hidden=16, epochs=1, seed=0, **kw).fit(cyclic(30, 10, 6))
    if streamable(model._module.core):
        pytest.skip("this model does stream")
    with pytest.raises(ValueError, match="use_cache=True is available for recurrent models and for causal transformers"):
        model.generate(np.array([[0, 1]]), 3, use_cache=True)


def test_a_non_causal_linear_attention_model_cannot_use_the_cache():
    model = sc.create("linear_attention", vocab_size=6, hidden=16, epochs=1, seed=0).fit(cyclic(30, 10, 6))
    with pytest.raises(ValueError, match="use_cache=True"):
        model.generate(np.array([[0, 1]]), 3, use_cache=True)


# --------------------------------------------------------------------------------- validation ---
@pytest.mark.parametrize("kw,match", [({"temperature": -1}, "temperature"), ({"top_k": 0}, "top_k"), ({"top_p": 0.0}, "top_p"), ({"top_p": 1.5}, "top_p")])
def test_bad_sampling_options_are_refused(counter, kw, match):
    with pytest.raises(ValueError, match=match):
        counter.generate(np.array([[0, 1]]), 2, **kw)


def test_architecture_passes_the_options_through_and_refuses_the_cache():
    m = sc.Architecture(blocks=["gru"], hidden=16, vocab_size=5, epochs=2, seed=0).fit(cyclic())
    assert m.generate(np.array([[0, 1]]), 4, temperature=1.0, seed=2).shape == (1, 6)
    with pytest.raises(ValueError, match="use_cache=True"):
        m.generate(np.array([[0, 1]]), 4, use_cache=True)


def test_cnn1d_still_refuses_to_generate_whatever_options_are_given():
    r = np.random.default_rng(0)
    model = sc.create("cnn1d", hidden=8, epochs=1).fit(r.normal(size=(20, 8, 2)).astype("float32"), r.integers(0, 2, 20))
    with pytest.raises(ValueError, match="cnn1d cannot generate"):
        model.generate(np.array([[1, 2]]), 2, temperature=1.0)


def test_a_pad_id_outside_the_vocabulary_is_fine_and_never_reaches_the_model(counter):
    for pad in (-1, 99):
        out = counter.generate(np.array([[0, 1], [2, 3]]), 8, stop_ids=[4], pad_id=pad)
        assert out.tolist() == [[0, 1, 2, 3, 4], [2, 3, 4, pad, pad]]
        cached = counter.generate(np.array([[0, 1], [2, 3]]), 8, stop_ids=[4], pad_id=pad, use_cache=True)
        assert cached.tolist() == out.tolist()
