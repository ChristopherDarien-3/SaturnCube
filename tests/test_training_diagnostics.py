import numpy as np
import pytest
import torch
import torch.nn as nn

import saturncube as sc
from saturncube.base import BaseModel, GRAD_SPIKE_RATIO, LOSS_JUMP_FACTOR


def tabular(n=96, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6)).astype("float32")
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.module.parameters()])


# ----------------------------------------------------------------------------- the report ---
def test_a_report_before_training_says_so():
    r = sc.MLP(seed=0).training_report()
    assert r.status == "not trained" and "not been fitted" in str(r)


def test_a_report_after_training_has_losses_steps_and_gradient_norms():
    X, y = tabular(96)
    m = sc.MLP(seed=0, epochs=5, batch_size=32).fit(X, y)
    r = m.training_report()
    assert r.status == "ok" and r["epochs_run"] == 5 and r["loss_first"] > r["loss_last"] > 0
    g = r["grad_norm"]
    assert g["steps"] == 15 and len(g["per_epoch_mean"]) == 5 and g["max"] >= g["typical"] > 0 and g["clipped_steps"] == 0
    text = str(r)
    assert "Training report" in text and "Epochs run:       5" in text and "Gradient norm:" in text and "Diverged" not in text


def test_the_report_converts_to_a_plain_dict():
    X, y = tabular()
    d = sc.MLP(seed=0, epochs=2).fit(X, y).training_report().to_dict()
    assert d["status"] == "ok" and set(d) >= {"loss_first", "loss_last", "grad_norm", "observations", "clip_grad_norm"}


# ------------------------------------------------------------- measuring changes nothing ---
def test_measuring_gradients_does_not_change_training():
    X, y = tabular()
    on = sc.MLP(seed=3, epochs=6).fit(X, y)
    off = sc.MLP(seed=3, epochs=6, track_gradients=False).fit(X, y)
    assert torch.equal(weights(on), weights(off))


def test_a_clip_threshold_that_is_never_reached_changes_nothing():
    X, y = tabular()
    plain = sc.MLP(seed=3, epochs=6).fit(X, y)
    clipped = sc.MLP(seed=3, epochs=6, clip_grad_norm=1e9).fit(X, y)
    assert torch.equal(weights(plain), weights(clipped)) and clipped.training_report()["grad_norm"]["clipped_steps"] == 0


def test_with_tracking_off_the_report_says_gradients_were_not_recorded():
    X, y = tabular()
    r = sc.MLP(seed=0, epochs=2, track_gradients=False).fit(X, y).training_report()
    assert r["grad_norm"] is None and "not recorded" in str(r)


# -------------------------------------------------------------------------------- clipping ---
def test_clipping_limits_the_update_and_reports_the_norm_before_clipping():
    X, y = tabular(32)
    # SGD, where the size of an update follows the size of the gradient. (Adam rescales gradients, so a uniform clip changes
    # its updates much less: that is a property of Adam, see docs/TRAINING_DIAGNOSTICS.md.)
    start = sc.MLP(seed=1, epochs=1, batch_size=32, optimizer="sgd")
    start.prepare(6, 2, "classification")
    w0 = weights(start)
    free = sc.MLP(seed=1, epochs=1, batch_size=32, optimizer="sgd").fit(X, y)
    tight = sc.MLP(seed=1, epochs=1, batch_size=32, optimizer="sgd", clip_grad_norm=1e-6).fit(X, y)
    assert (weights(tight) - w0).norm() < (weights(free) - w0).norm() * 1e-3
    g_free, g_tight = free.training_report()["grad_norm"], tight.training_report()["grad_norm"]
    assert g_tight["max"] == pytest.approx(g_free["max"], rel=1e-5)                       # one step: the same gradient, measured before clipping
    assert g_tight["clipped_steps"] == g_tight["steps"] == 1 and "1 of 1 steps were clipped" in str(tight.training_report())


@pytest.mark.parametrize("bad", [0, -1.0, "a", True, [1]])
def test_clip_grad_norm_must_be_a_positive_number_or_none(bad):
    with pytest.raises(ValueError, match="clip_grad_norm must be None"):
        sc.MLP(clip_grad_norm=bad)


def test_clip_grad_norm_is_an_architecture_setting_that_survives_a_config_round_trip():
    m = sc.Architecture(blocks=["gru"], hidden=8, clip_grad_norm=0.5, epochs=1)
    assert m.to_config()["clip_grad_norm"] == 0.5
    assert sc.Architecture.from_config(m.to_config()).clip_grad_norm == 0.5
    with pytest.raises(ValueError, match="belongs on Architecture"):
        sc.Architecture(blocks=[("gru", {"clip_grad_norm": 1.0})])


# ------------------------------------------------------------------------------ divergence ---
class _Diverging(BaseModel):          # deliberately NOT registered: tests must not change the global registry
    """Produces NaN from its fourth call on."""
    def build(self, d_in, d_out):
        net = nn.Linear(d_in, d_out)
        net.calls = 0
        original = net.forward

        def forward(x):
            net.calls += 1
            out = original(x)
            return out * float("nan") if net.calls > 3 else out
        net.forward = forward
        return net


def test_a_nan_loss_stops_training_with_a_message_that_says_where_and_what_to_try():
    X, y = tabular(96)
    m = _Diverging(seed=0, epochs=5, batch_size=32)
    with pytest.raises(sc.TrainingDivergedError, match=r"the loss became NaN at epoch 2, step 1 .*last finite batch loss was .*clip_grad_norm=1\.0") as e:
        m.fit(X, y)
    assert "lr=1e-4" in str(e.value) and "training_report()" in str(e.value)
    r = m.training_report()
    assert r.status.startswith("diverged") and r["diverged"]["epoch"] == 1 and r["diverged"]["step"] == 0
    assert "Diverged:" in str(r) and r["epochs_run"] == 1


def test_a_real_learning_rate_blow_up_is_detected():
    r = np.random.default_rng(0)
    X = r.normal(size=(64, 4)).astype("float32")
    y = (X[:, 0] * 1e3).astype("float32")
    with pytest.raises(sc.TrainingDivergedError):
        sc.MLP(seed=0, epochs=30, lr=1e8, normalize=False, optimizer="sgd").fit(X, y)


def test_a_benchmark_keeps_going_and_shows_the_divergence_message():
    X, y = tabular(80)
    res = sc.benchmark({"bad": lambda seed: _Diverging(seed=seed, epochs=4), "good": ("mlp", {"epochs": 3})}, X, y, seeds=1, show=False)
    assert res.errors["bad"] and "training diverged" in str(res.errors["bad"]) and not res.errors["good"]


# --------------------------------------------------------------------------- observations ---
def test_a_loss_jump_is_described_with_its_threshold():
    X, y = tabular()
    m = sc.MLP(seed=0, epochs=3).fit(X, y)
    m.history_["loss"] = [1.0, 0.01, 0.01 * LOSS_JUMP_FACTOR * 1.5]
    notes = m.training_report()["observations"]
    assert len(notes) == 1 and "rose from 0.01 to 0.15 at epoch 3" in notes[0] and "flagged above 10 times" in notes[0]
    m.history_["loss"] = [1.0, 0.01, 0.01 * LOSS_JUMP_FACTOR * 0.9]
    assert m.training_report()["observations"] == []


def test_a_gradient_spike_is_described_only_above_its_threshold():
    X, y = tabular()
    m = sc.MLP(seed=0, epochs=3).fit(X, y)
    m._grad_hist = {"mean": [1.0, 1.0, 1.0], "max": [1.0, 1.0, GRAD_SPIKE_RATIO * 1.5], "clipped": [0, 0, 0], "steps": [3, 3, 3]}
    notes = m.training_report()["observations"]
    assert any("gradient spikes" in n and "150 times" in n for n in notes)
    m._grad_hist["max"] = [1.0, 1.0, GRAD_SPIKE_RATIO * 0.9]
    assert not any("gradient spikes" in n for n in m.training_report()["observations"])


# ------------------------------------------------------------- other learning rules, other models ---
def test_a_model_with_its_own_learning_rule_still_trains_and_reports_without_gradient_norms():
    X, y = tabular(80)
    m = sc.create("dfa", seed=0, epochs=3).fit(X, y)
    r = m.training_report()
    assert r.status == "ok" and r["grad_norm"] is None


def test_a_saved_and_loaded_model_can_still_produce_a_report(tmp_path):
    X, y = tabular()
    m = sc.MLP(seed=0, epochs=2).fit(X, y)
    path = str(tmp_path / "m.pt")
    m.save(path)
    assert sc.MLP.load(path).training_report().status in ("ok", "not trained")


def test_stacked_architectures_report_gradient_norms_too():
    r = np.random.default_rng(0)
    X = r.normal(size=(60, 8, 2)).astype("float32")
    m = sc.Architecture(blocks=["gru", "tcn"], hidden=8, epochs=3, seed=0).fit(X, (X[:, :, 0].mean(1) > 0).astype(int))
    assert m.training_report()["grad_norm"]["steps"] > 0


def test_these_tests_leave_the_global_registry_alone():
    assert "test_diverging" not in sc.available(include_hidden=True)
