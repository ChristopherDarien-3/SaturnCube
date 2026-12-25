import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from saturncube.base import TrainingCallback, TrainingDivergedError
from saturncube.trainer import EMA, Trainer


def tiny(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))


def data(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 4, generator=g)
    return X, X[:, :1] * 2 + 0.5


def chunks(X, y, size=16):
    return [(X[i:i + size], y[i:i + size]) for i in range(0, len(X), size)]


def mse_step(model):
    def step(batch):
        x, y = batch
        return {"loss": F.mse_loss(model(x), y)}
    return step


# --------------------------------------------------------------------------------- the loop ---
def test_loss_falls_and_history_is_filled():
    model = tiny()
    X, y = data()
    tr = Trainer(model, optimizer="sgd", lr=0.05, seed=0, track_gradients=True)
    assert tr.fit(chunks(X, y), mse_step(model), epochs=8) is tr
    assert len(tr.history_["loss"]) == 8 and tr.history_["loss"][-1] < tr.history_["loss"][0]
    r = tr.training_report()
    assert r.status == "ok" and r["epochs_run"] == 8 and r["loss_min"] <= r["loss_last"]
    assert r["best_epoch"] is None and r["diverged"] is None and r["observations"] == []
    assert r["grad_norm"]["steps"] == 8 * 4 and r["grad_norm"]["clipped_steps"] == 0
    assert "Training report" in str(r) and "Gradient norm:" in str(r) and "Diverged" not in str(r)


def test_gradient_norms_are_recorded_only_when_needed():
    model = tiny()
    X, y = data()
    plain = Trainer(model, optimizer="sgd", lr=0.05, seed=0).fit(chunks(X, y), mse_step(model), epochs=1)
    assert plain.training_report()["grad_norm"] is None                    # no clipping: no extra pass
    clipped = Trainer(model, optimizer="sgd", lr=0.05, seed=0, clip_grad_norm=10.0).fit(chunks(X, y), mse_step(model), epochs=1)
    assert clipped.training_report()["grad_norm"]["steps"] == 4


def test_extras_are_recorded_per_epoch():
    model = tiny()
    X, y = data(32)

    def step(batch):
        x, yy = batch
        loss = F.mse_loss(model(x), yy)
        return {"loss": loss, "scale": 2.0, "count": 3, "aux": loss.detach() * 10, "note": "ignored"}

    tr = Trainer(model, optimizer="sgd", seed=0).fit(chunks(X, y, 8), step, epochs=3)
    assert tr.history_["scale"] == [2.0] * 3 and tr.history_["count"] == [3.0] * 3
    assert tr.history_["aux"][0] > 0 and "note" not in tr.history_


def test_a_dict_batch_moves_to_the_device_recursively():
    model = tiny()
    X, y = data(16)
    seen = {}

    def step(batch):
        seen.update(batch)
        return {"loss": F.mse_loss(model(batch["x"]), batch["y"])}

    Trainer(model, optimizer="sgd", device="cpu").fit(
        [{"x": X, "y": y, "tag": "keep", "pair": [X, (y, 3)]}], step, epochs=1)
    assert seen["x"].device.type == "cpu" and seen["tag"] == "keep"
    assert seen["pair"][0].device.type == "cpu" and isinstance(seen["pair"][1], tuple)


def test_seed_makes_a_stochastic_step_reproducible():
    X, y = data(16)

    def run(seed):
        model = tiny(seed=1)

        def step(batch):
            x, yy = batch
            return {"loss": F.mse_loss(model(x), yy) + torch.rand(())}

        return Trainer(model, optimizer="sgd", lr=0.05, seed=seed).fit([(X, y)], step, epochs=2).history_["loss"]

    assert run(0) == run(0)
    assert run(0) != run(1)


# -------------------------------------------------------------------------------- callbacks ---
class Recorder(TrainingCallback):
    def __init__(self):
        self.log = []

    def on_train_begin(self, model):
        self.log.append(("begin", model))

    def on_epoch_end(self, model, epoch, logs):
        self.log.append(("epoch", epoch, dict(logs)))

    def on_train_end(self, model):
        self.log.append(("end", model))


def test_callbacks_fire_begin_each_epoch_and_end():
    model = tiny()
    rec = Recorder()
    X, y = data(32)
    Trainer(model, optimizer="sgd", callbacks=[rec]).fit(chunks(X, y, 8), mse_step(model), epochs=3)
    assert [e[0] for e in rec.log] == ["begin", "epoch", "epoch", "epoch", "end"]
    assert [e[1] for e in rec.log if e[0] == "epoch"] == [0, 1, 2]
    assert all("loss" in e[2] for e in rec.log if e[0] == "epoch")
    assert rec.log[0][1] is model and rec.log[-1][1] is model


def test_callbacks_end_also_after_a_divergence():
    model = tiny()
    rec = Recorder()
    X, y = data(16)

    def step(batch):
        x, yy = batch
        return {"loss": F.mse_loss(model(x), yy) * float("nan")}

    with pytest.raises(TrainingDivergedError):
        Trainer(model, optimizer="sgd", callbacks=[rec]).fit([(X, y)], step, epochs=2)
    assert [e[0] for e in rec.log] == ["begin", "end"]


# -------------------------------------------------------------------------------------- EMA ---
class Buffered(nn.Module):
    def __init__(self, value, seen):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([value], dtype=torch.float32))
        self.register_buffer("running", torch.tensor([value], dtype=torch.float32))
        self.register_buffer("seen", torch.tensor(seen, dtype=torch.long))


def test_ema_moves_the_target_toward_the_source_and_copies_non_float_buffers():
    src, tgt = Buffered(1.0, 7), Buffered(0.0, 0)
    ema = EMA(src, tgt, decay=0.9)
    assert tgt.weight.requires_grad  # the target is not frozen
    ema.update()
    assert tgt.weight.item() == pytest.approx(0.1) and tgt.running.item() == pytest.approx(0.1)
    assert tgt.seen.item() == 7
    ema.update(decay=0.5)
    assert tgt.weight.item() == pytest.approx(0.55) and tgt.running.item() == pytest.approx(0.55)


def test_ema_rejects_mismatched_modules():
    with pytest.raises(ValueError, match="the same parameters"):
        EMA(nn.Linear(2, 3), nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 2)))


def test_ema_updates_after_every_optimizer_step():
    model = tiny()
    target = copy.deepcopy(model)
    ema = EMA(model, target, decay=0.5)
    X, y = data(32)
    Trainer(model, optimizer="sgd", lr=0.05, accumulate=2, ema=ema).fit(chunks(X, y, 8), mse_step(model), epochs=1)
    assert not all(torch.equal(a, b) for a, b in zip(model.parameters(), target.parameters()))


# ------------------------------------------------------------------------- accumulation ---
def test_accumulate_two_matches_one_step_on_the_concatenated_batch():
    base = tiny()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    X, y = data(32)
    batches = [(X[:16], y[:16]), (X[16:], y[16:])]
    Trainer(a, optimizer="sgd", lr=0.1, accumulate=2).fit(batches, mse_step(a), epochs=1)
    opt = torch.optim.SGD(b.parameters(), lr=0.1)
    opt.zero_grad()
    F.mse_loss(b(X), y).backward()
    opt.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


# ------------------------------------------------------------------------------- clipping ---
def test_clip_grad_norm_bounds_the_gradients():
    model = tiny()
    X, y = data(16)
    tr = Trainer(model, optimizer="sgd", lr=0.1, clip_grad_norm=1e-3)
    tr.fit([(X, y)], mse_step(model), epochs=1)
    total = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).norm().item()
    assert total <= 1e-3 + 1e-7
    g = tr.training_report()["grad_norm"]
    assert g["steps"] == 1 and g["clipped_steps"] == 1 and g["max"] > 1e-3


# ------------------------------------------------------------------------------ divergence ---
def test_a_nan_loss_raises_training_diverged_error():
    model = tiny()
    X, y = data(16)
    calls = {"n": 0}

    def step(batch):
        calls["n"] += 1
        x, yy = batch
        loss = F.mse_loss(model(x), yy)
        return {"loss": loss * float("nan") if calls["n"] > 2 else loss}

    tr = Trainer(model, optimizer="sgd", lr=0.1)
    with pytest.raises(TrainingDivergedError, match=r"the loss became NaN at epoch 2, step 1"):
        tr.fit([(X, y), (X, y)], step, epochs=3)
    r = tr.training_report()
    assert r.status.startswith("diverged") and r["diverged"]["epoch"] == 1 and r["diverged"]["step"] == 0
    assert r["epochs_run"] == 1 and "Diverged:" in str(r) and "last finite batch loss" in str(r)


# ------------------------------------------------------------- scheduler and optimizer ---
def test_a_scheduler_instance_is_stepped_once_per_epoch():
    model = tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    X, y = data(32)
    Trainer(model, optimizer=opt, scheduler=sched).fit(chunks(X, y, 8), mse_step(model), epochs=3)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * 0.5 ** 3)


def test_an_optimizer_instance_is_used_as_is():
    model = tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    tr = Trainer(model, optimizer=opt)
    assert tr.optimizer is opt
    before = [p.detach().clone() for p in model.parameters()]
    X, y = data(32)
    tr.fit(chunks(X, y, 8), mse_step(model), epochs=2)
    assert len(tr.history_["loss"]) == 2
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


# ------------------------------------------------------------------------------ validation ---
def test_validation_metrics_appear_as_val_keys():
    model = tiny()
    X, y = data(48)

    def step(batch):
        x, yy = batch
        return {"loss": F.mse_loss(model(x), yy)}

    def val_step(batch):
        x, yy = batch
        with torch.no_grad():
            return {"loss": F.mse_loss(model(x), yy), "mae": (model(x) - yy).abs().mean()}

    tr = Trainer(model, optimizer="sgd", lr=0.05, seed=0)
    tr.fit(chunks(X[:32], y[:32], 8), step, epochs=2, val_batches=[(X[32:], y[32:])], val_step=val_step)
    assert len(tr.history_["val_loss"]) == 2 and len(tr.history_["val_mae"]) == 2
    assert tr.training_report()["val_loss_min"] is not None
    assert model.training  # validation put the model in eval, and training resumed


def test_one_shot_batches_are_refused_and_a_factory_streams_every_epoch():
    model = torch.nn.Linear(2, 1)
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.01))
    data = [torch.ones(4, 2) for _ in range(3)]

    def step(batch):
        return {"loss": model(batch).pow(2).mean()}

    with pytest.raises(ValueError, match="one-shot"):
        trainer.fit((b for b in data), step, epochs=2)
    with pytest.raises(ValueError, match="one-shot"):
        trainer.fit(data, step, epochs=2, val_batches=iter(data))
    trainer.fit(lambda: (b for b in data), step, epochs=3, val_batches=lambda: iter(data))
    assert len(trainer.history_["loss"]) == len(trainer.history_["val_loss"]) == 3
