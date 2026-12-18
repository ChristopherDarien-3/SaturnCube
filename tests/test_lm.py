import inspect
import math

import numpy as np
import pytest
import torch

import saturncube as sc
from saturncube.lm import CHECKPOINT_FORMAT, lr_multiplier


def cyclic(n=96, T=14, vocab=5, seed=0):
    start = np.random.default_rng(seed).integers(0, vocab, n)
    return (start[:, None] + np.arange(T)[None, :]) % vocab


def gru(**kw):
    return sc.create("gru", vocab_size=5, hidden=16, seed=0, lr=0.02, **kw)


def weights(model):
    return torch.cat([p.detach().flatten() for p in model._module.parameters()])


# ---------------------------------------------------------------------------------- pack_tokens ---
def test_pack_tokens_concatenates_with_eos_and_cuts_equal_rows():
    rows = sc.pack_tokens([[1, 2, 3], [4, 5], [6]], block_size=4, eos_id=0)
    assert rows.dtype == np.int64 and rows.tolist() == [[1, 2, 3, 0], [4, 5, 0, 6]]            # the trailing eos fell into the dropped remainder


def test_pack_tokens_can_pad_the_remainder_and_validates_its_arguments():
    assert sc.pack_tokens([[1, 2, 3, 4, 5]], 4, drop_remainder=False, pad_id=9).tolist() == [[1, 2, 3, 4], [5, 9, 9, 9]]
    with pytest.raises(ValueError, match="pad_id is required"):
        sc.pack_tokens([[1, 2, 3, 4, 5]], 4, drop_remainder=False)
    with pytest.raises(ValueError, match="at least 2"):
        sc.pack_tokens([[1]], 1)
    with pytest.raises(ValueError, match="fewer than one block"):
        sc.pack_tokens([[1, 2]], 5)


# ------------------------------------------------------------------------------------ schedule ---
def test_learning_rate_schedule_shapes():
    warm = [lr_multiplier(s, 100, 10, "cosine", 0.1) for s in range(10)]
    assert warm == pytest.approx([(s + 1) / 10 for s in range(10)])
    assert lr_multiplier(10, 100, 10, "cosine", 0.1) == pytest.approx(1.0)
    assert lr_multiplier(99, 100, 10, "cosine", 0.1) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 89 / 90)))
    assert lr_multiplier(55, 100, 10, "cosine", 0.0) == pytest.approx(0.5 * (1 + math.cos(math.pi * 45 / 90)))
    assert lr_multiplier(55, 100, 10, "linear", 0.2) == pytest.approx(1 - 0.8 * 45 / 90)
    assert lr_multiplier(77, 100, 10, "constant", 0.0) == 1.0


def test_the_recorded_learning_rates_follow_warmup_then_cosine_to_the_floor():
    m = gru().fit_lm(cyclic(), max_steps=40, batch_size=16, warmup_steps=8, scheduler="cosine", min_lr_ratio=0.1)
    lrs = m.lm_history_["lr"]
    assert lrs[0] == pytest.approx(0.02 / 8) and lrs[7] == pytest.approx(0.02) and lrs == pytest.approx([0.02 * lr_multiplier(s, 40, 8, "cosine", 0.1) for s in range(40)])
    assert lrs[-1] < 0.02 * 0.15


# --------------------------------------------------------------------------------- learning ---
def test_the_trainer_learns_the_cycle_and_generation_continues_it():
    m = gru().fit_lm(cyclic(), val_tokens=cyclic(24, seed=5), max_steps=70, batch_size=16, warmup_steps=5, eval_every=35)
    h = m.lm_history_
    assert h["loss"][0] > 1.0 and h["loss"][-1] < 0.05 and h["steps_trained"] == 70 and h["tokens_per_second"] > 0
    assert h["val_step"] == [35, 70] and h["val_ppl"] == pytest.approx([math.exp(v) for v in h["val_loss"]]) and h["val_ppl"][-1] < 1.2
    assert m.generate(np.array([[0, 1, 2]]), 6).tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3]]
    r = m.training_report()
    assert r.status == "ok" and r["epochs_run"] >= 1 and r["grad_norm"]["steps"] == 70


def test_epochs_set_the_number_of_steps_when_max_steps_is_not_given():
    m = gru().fit_lm(cyclic(96), epochs=3, batch_size=16)
    assert m.lm_history_["steps_trained"] == 18                           # 96 rows // (16 * 1) = 6 steps per epoch


# --------------------------------------------------------------------- accumulation is exact ---
def test_gradient_accumulation_equals_one_big_batch():
    data = cyclic(128)
    big = gru().fit_lm(data, max_steps=6, batch_size=32, grad_accum=1, scheduler="constant", seed=4)
    acc = gru().fit_lm(data, max_steps=6, batch_size=8, grad_accum=4, scheduler="constant", seed=4)
    assert torch.allclose(weights(big), weights(acc), atol=1e-6)
    assert big.lm_history_["loss"] == pytest.approx(acc.lm_history_["loss"], abs=1e-5)


def test_accumulation_weights_a_short_last_micro_batch_by_its_tokens():
    data = cyclic(40)
    big = gru().fit_lm(data, max_steps=1, batch_size=40, grad_accum=1, scheduler="constant", seed=1)
    acc = gru().fit_lm(data, max_steps=1, batch_size=16, grad_accum=3, scheduler="constant", seed=1)        # micro-batches of 16, 16 and 8 rows
    assert torch.allclose(weights(big), weights(acc), atol=1e-6)


# ------------------------------------------------------------------------------------ clipping ---
def test_clipping_applies_to_the_whole_gradient_and_the_recorded_norm_is_before_clipping():
    data = cyclic()
    free = sc.create("gru", vocab_size=5, hidden=16, seed=0, lr=0.5, optimizer="sgd").fit_lm(data, max_steps=1, batch_size=32, scheduler="constant")
    tight = sc.create("gru", vocab_size=5, hidden=16, seed=0, lr=0.5, optimizer="sgd").fit_lm(data, max_steps=1, batch_size=32, scheduler="constant", clip_grad_norm=1e-4)
    start = sc.create("gru", vocab_size=5, hidden=16, seed=0).prepare(1, 5, "classification")
    assert (weights(tight) - weights(start)).norm() < 1e-3 * (weights(free) - weights(start)).norm()
    assert tight.lm_history_["grad_norm"][0] == pytest.approx(free.lm_history_["grad_norm"][0], rel=1e-5)


# ------------------------------------------------------------------------------ mixed precision ---
def test_bf16_mixed_precision_trains_on_the_cpu():
    m = sc.create("transformer_decoder", vocab_size=5, hidden=16, seed=0, lr=0.01).fit_lm(cyclic(), max_steps=30, batch_size=16, amp="bf16")
    h = m.lm_history_
    assert all(math.isfinite(x) for x in h["loss"]) and h["loss"][-1] < h["loss"][0]


@pytest.mark.parametrize("amp,match", [("fp16", "needs a CUDA device"), ("int8", "amp must be")])
def test_unsupported_amp_options_are_refused(amp, match):
    with pytest.raises(ValueError, match=match):
        gru().fit_lm(cyclic(), max_steps=1, amp=amp)


# ----------------------------------------------------------------------------------- resume ---
def test_resuming_from_a_checkpoint_reproduces_an_uninterrupted_run_exactly(tmp_path):
    data, path = cyclic(96), str(tmp_path / "ck.pt")
    full = gru().fit_lm(data, max_steps=24, batch_size=16, warmup_steps=4, seed=2)
    first = gru().fit_lm(data, max_steps=24, batch_size=16, warmup_steps=4, seed=2, stop_at_step=10, checkpoint_path=path)
    assert first.lm_history_["steps_trained"] == 10 and first.lm_history_["max_steps"] == 24
    resumed = gru().fit_lm(data, max_steps=24, batch_size=16, warmup_steps=4, seed=2, resume_from=path)
    assert resumed.lm_history_["steps_trained"] == 24
    assert torch.equal(weights(resumed), weights(full))
    assert resumed.lm_history_["loss"] == full.lm_history_["loss"] and resumed.lm_history_["lr"] == full.lm_history_["lr"]


def test_resuming_refuses_settings_that_would_change_the_schedule(tmp_path):
    path = str(tmp_path / "ck.pt")
    gru().fit_lm(cyclic(), max_steps=20, batch_size=16, stop_at_step=5, checkpoint_path=path)
    for change in ({"max_steps": 30}, {"batch_size": 8}, {"warmup_steps": 3}, {"scheduler": "linear"}):
        kw = dict(max_steps=20, batch_size=16)
        kw.update(change)
        with pytest.raises(ValueError, match="cannot resume with different settings"):
            gru().fit_lm(cyclic(), resume_from=path, **kw)


def test_a_checkpoint_is_plain_tensors_and_numbers_and_a_foreign_file_is_refused(tmp_path):
    path = str(tmp_path / "ck.pt")
    gru().fit_lm(cyclic(), max_steps=6, batch_size=16, checkpoint_path=path, checkpoint_every=3)
    ck = torch.load(path, map_location="cpu", weights_only=True)                   # would raise if the file held arbitrary objects
    assert ck["format"] == CHECKPOINT_FORMAT and ck["step"] == 6 and set(ck) >= {"model", "optimizer", "scheduler", "generator", "perm", "history"}
    other = str(tmp_path / "other.pt")
    torch.save({"format": "something/else"}, other)
    with pytest.raises(ValueError, match="not a SaturnCube language-model checkpoint"):
        gru().fit_lm(cyclic(), max_steps=6, batch_size=16, resume_from=other)


# ----------------------------------------------------------------------------------- failures ---
def test_a_diverging_run_stops_with_the_usual_message_and_a_report():
    m = gru()
    m.prepare(1, 5, "classification")
    net, calls, original = m._module, [0], m._module.forward

    def forward(x):                                  # a network that blows up on its third call (a GRU's gates keep its loss finite, so force it)
        calls[0] += 1
        out = original(x)
        return out * float("nan") if calls[0] >= 3 else out

    net.forward = forward
    with pytest.raises(sc.TrainingDivergedError, match=r"became NaN at optimiser step 3 \(the last finite loss was .*warmup_steps.*clip_grad_norm=1\.0"):
        m.fit_lm(cyclic(), max_steps=30, batch_size=16, scheduler="constant")
    assert m._diverged["step"] == 2 and m.training_report is not None


@pytest.mark.parametrize("kw,match", [({"max_steps": 0}, "nothing to train"), ({"grad_accum": 0}, "grad_accum"), ({"scheduler": "step"}, "scheduler must be"),
                                      ({"warmup_steps": 99, "max_steps": 10}, "warmup_steps"), ({"min_lr_ratio": 2}, "min_lr_ratio")])
def test_bad_settings_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        gru().fit_lm(cyclic(), **{"max_steps": 5, **kw})


def test_bad_data_and_models_are_refused():
    with pytest.raises(ValueError, match="needs a model created with vocab_size"):
        sc.create("gru", hidden=8).fit_lm(cyclic())
    with pytest.raises(ValueError, match="token ids must be in"):
        gru().fit_lm(cyclic() + 10, max_steps=1)
    with pytest.raises(ValueError, match="integer array of shape"):
        gru().fit_lm(cyclic().astype(float), max_steps=1)
    with pytest.raises(ValueError, match="integer array of shape"):
        gru().fit_lm(cyclic()[0], max_steps=1)
    with pytest.raises(ValueError, match="first-order optimizer"):
        sc.create("gru", vocab_size=5, hidden=8, optimizer="lbfgs").fit_lm(cyclic(), max_steps=1)
    with pytest.raises(ValueError, match="val_tokens must be"):
        gru().fit_lm(cyclic(), val_tokens=cyclic() + 10, max_steps=1)


def test_architectures_train_as_language_models_and_non_causal_ones_are_refused():
    m = sc.Architecture(blocks=["gru"], hidden=16, vocab_size=5, seed=0, lr=0.02).fit_lm(cyclic(), max_steps=40, batch_size=16)
    assert m.lm_history_["loss"][-1] < m.lm_history_["loss"][0]
    with pytest.raises(ValueError, match="language-model training needs a causal stack"):
        sc.Architecture(blocks=["tcn", "cnn1d"], hidden=8, vocab_size=5).fit_lm(cyclic(), max_steps=1)


# ------------------------------------------------------------------------------- perf canary ---
@pytest.mark.slow
def test_throughput_and_memory_stay_within_a_generous_budget():
    """A canary, not a benchmark: 20 steps of a small GRU measured about 39,000 tokens/s and 2 s here (Windows
    laptop, CPU). The limits are roughly 20x looser, so they catch a real regression (an accidental quadratic
    path, a leak) without failing on a slower machine. The memory part needs the POSIX resource module."""
    import time

    try:
        import resource
        base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        base = None
    data = cyclic(128, 32)
    t0 = time.perf_counter()
    m = sc.create("gru", vocab_size=5, hidden=32, seed=0, lr=0.01).fit_lm(data, max_steps=20, batch_size=16)
    seconds = time.perf_counter() - t0
    assert m.lm_history_["tokens_per_second"] > 2000
    assert seconds < 120
    if base is not None:
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - base < 500


# -------------------------------------------------------------------------- a real small corpus ---
def test_end_to_end_on_real_text_tokenize_pack_train_evaluate_generate():
    """Python's own `textwrap` and `json.decoder` sources as an offline real corpus: tokenizer -> packed rows -> fit_lm -> generate."""
    import json.decoder
    import textwrap
    docs = [inspect.getsource(textwrap), inspect.getsource(json.decoder)]
    tok = sc.BPETokenizer(120, special_tokens=["<pad>", "<eos>"]).train(docs)
    rows = sc.pack_tokens([tok.encode(d, eos=True) for d in docs], block_size=33, eos_id=None)
    assert rows.max() < tok.vocab_size and len(rows) > 40
    split = int(len(rows) * 0.85)
    train, val = rows[:split], rows[split:]
    model = sc.create("gru", vocab_size=tok.vocab_size, hidden=48, seed=0, lr=0.01)
    initial = math.log(tok.vocab_size)                                         # a model that knows nothing
    model.fit_lm(train, val_tokens=val, max_steps=60, batch_size=16, warmup_steps=5, eval_every=30, grad_accum=2)
    h = model.lm_history_
    assert h["val_loss"][-1] < initial * 0.75 and h["val_loss"][-1] < h["val_loss"][0]
    prompt = np.array([tok.encode("def ")])
    out = model.generate(prompt, 12, temperature=0.8, top_k=20, seed=1)
    assert out.shape == (1, prompt.shape[1] + 12) and isinstance(tok.decode(out[0]), str) and out.max() < tok.vocab_size


def test_a_model_prepared_with_another_readout_is_switched_to_per_position_output():
    m = gru()
    m.prepare(1, 5, "classification")                          # built with the default readout, which gives one output per sequence
    assert m._module.readout == "last"
    m.fit_lm(cyclic(), max_steps=40, batch_size=16)
    assert m._module.readout == "all" and m.lm_history_["loss"][-1] < m.lm_history_["loss"][0]


def test_a_core_without_per_position_output_is_refused_clearly():
    with pytest.raises(ValueError, match="cannot give an output per position"):
        sc.create("perceiver", vocab_size=5, hidden=16).fit_lm(cyclic(), max_steps=1)
