"""The MLflow integration and the training callback mechanism (mlflow itself is optional)."""
import importlib.util
import sys

import numpy as np
import pytest

import saturncube as sc


class Recorder(sc.TrainingCallback):
    def __init__(self):
        self.events = []

    def on_train_begin(self, model):
        self.events.append(("begin", model))

    def on_epoch_end(self, model, epoch, logs):
        self.events.append(("epoch", epoch, dict(logs)))

    def on_train_end(self, model):
        self.events.append(("end", model))


def data(n=60):
    r = np.random.default_rng(0)
    X = r.normal(size=(n, 4)).astype("float32")
    return X, (X[:, 0] > 0).astype(int)


def test_fit_calls_callbacks_for_each_epoch_in_order():
    X, y = data()
    rec = Recorder()
    sc.MLP(epochs=3, seed=0).fit(X, y, callbacks=[rec])
    assert [e[0] for e in rec.events] == ["begin"] + ["epoch"] * 3 + ["end"]
    assert [e[1] for e in rec.events if e[0] == "epoch"] == [0, 1, 2]
    assert all("loss" in e[2] and "val_loss" not in e[2] for e in rec.events if e[0] == "epoch")


def test_validation_loss_reaches_the_callback_when_validation_runs():
    X, y = data()
    rec = Recorder()
    sc.MLP(epochs=2, seed=0).fit(X, y, val_data=(X[:10], y[:10]), callbacks=[rec])
    assert all("val_loss" in e[2] for e in rec.events if e[0] == "epoch")


def test_fit_lm_calls_callbacks_too():
    rec = Recorder()
    toks = np.random.default_rng(0).integers(0, 5, (32, 8))
    sc.GRU(vocab_size=5, hidden=8, seed=0).fit_lm(toks, max_steps=5, batch_size=8, callbacks=[rec])
    kinds = [e[0] for e in rec.events]
    assert kinds[0] == "begin" and kinds[-1] == "end" and "epoch" in kinds
    assert all({"loss", "lr", "grad_norm"} <= set(e[2]) for e in rec.events if e[0] == "epoch")


def test_the_end_hook_runs_even_when_training_diverges():
    class Ending(Recorder):
        pass

    X = np.random.default_rng(0).normal(size=(32, 4)).astype("float32")
    rec = Ending()
    with pytest.raises(sc.TrainingDivergedError):
        sc.MLP(epochs=30, lr=1e8, optimizer="sgd", normalize=False, seed=0).fit(X, (X[:, 0] * 1e3).astype("float32"), callbacks=[rec])
    assert rec.events[-1][0] == "end"


def test_the_mlflow_callback_without_mlflow_gives_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    cb = sc.MLflowCallback(experiment="demo")
    with pytest.raises(ImportError, match=r"saturncube\[mlflow\]"):
        cb.on_train_begin(sc.MLP())


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is None, reason="mlflow is not installed")
def test_a_real_local_tracking_run_and_a_benchmark(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.chdir(tmp_path)                                  # artifacts stay out of the repository
    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + str(tmp_path / "mlflow.db").replace("\\", "/"))  # MLflow 3 refuses the file store by default
    X, y = data(80)
    sc.MLP(epochs=2, seed=0).fit(X, y, callbacks=[sc.MLflowCallback(experiment="t", run_name="mlp")])
    res = sc.benchmark([("mlp", {"epochs": 2})], X, y, seeds=1, show=False)
    sc.mlflow.log_benchmark(res, experiment="t", run_name="bench")
    runs = mlflow.search_runs(experiment_names=["t"])
    assert len(runs) == 2
    assert {"params.model", "metrics.n_params"} <= set(runs.columns)
    assert (runs["tags.mlflow.runName"] == "bench").any()
