"""MLflow experiment tracking (optional, ``pip install "saturncube[mlflow]"``).

    import saturncube as sc
    model.fit(X, y, callbacks=[sc.MLflowCallback(experiment="iris", run_name="mlp")])
    sc.mlflow.log_benchmark(result, experiment="iris")          # a whole sc.benchmark as tracked runs

Logging is done by hand (``mlflow.log_*``), not with ``mlflow.pytorch.autolog``: autolog targets PyTorch
Lightning, and SaturnCube's trainer is its own loop. ``mlflow`` is imported only when a run is used.
"""
from __future__ import annotations

import numpy as np

from ..base import TrainingCallback
from . import optional_import


def _mlflow():
    return optional_import("mlflow", "mlflow", "experiment tracking")


def _params(model):
    """The settings worth recording from any SaturnCube model (only what it has)."""
    out = {"model": type(model).__name__, "family": getattr(model, "family", None)}
    for key in ("lr", "epochs", "batch_size", "weight_decay", "optimizer", "seed", "patience", "val_split",
                "clip_grad_norm", "hidden", "readout", "vocab_size", "task", "input_dim", "output_dim"):
        value = getattr(model, key, None)
        if value is not None:
            out[key] = str(value) if not isinstance(value, (int, float, str, bool)) else value
    return out


class MLflowCallback(TrainingCallback):
    """Training callback that records one MLflow run: the model's settings as parameters at the start, every
    epoch's metrics ({'loss', 'val_loss'} for fit, the LM record for fit_lm), and at the end the training report
    and parameter count as artifacts/metrics. Pass it to ``fit(..., callbacks=[...])`` (or ``fit_lm``)."""

    def __init__(self, experiment=None, run_name=None, tags=None, log_report=True):
        self.experiment, self.run_name, self.tags, self.log_report = experiment, run_name, dict(tags or {}), log_report
        self.run = None

    def on_train_begin(self, model):
        ml = _mlflow()
        if self.experiment:
            ml.set_experiment(self.experiment)
        self.run = ml.start_run(run_name=self.run_name)
        ml.log_params(_params(model))
        if self.tags:
            ml.set_tags(self.tags)

    def on_epoch_end(self, model, epoch, logs):
        ml = _mlflow()
        metrics = {k: float(v) for k, v in logs.items() if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(float(v))}
        if metrics:
            ml.log_metrics(metrics, step=int(epoch))

    def on_train_end(self, model):
        ml = _mlflow()
        try:
            if self.log_report:
                report = model.training_report()
                ml.log_text(str(report), "training_report.txt")
                ml.log_dict(report.to_dict(), "training_report.json")
                ml.log_metric("n_params", float(model.n_params))
        finally:
            ml.end_run()
            self.run = None


def log_benchmark(result, experiment=None, run_name=None):
    """Record a BenchmarkResult as one MLflow run: per model and metric the mean and std, the paired delta and the
    fit time as metrics, the settings as parameters, and the printed table as an artifact. Returns the run id."""
    ml = _mlflow()
    if experiment:
        ml.set_experiment(experiment)
    with ml.start_run(run_name=run_name or "saturncube-benchmark") as run:
        ml.log_params({"task": str(result.task), "metric": str(result.metric), "seeds": str(list(result.seeds)),
                       "n_runs": result.n_runs, "grouped": result.grouped, "walk_forward": result.walk is not None})
        for row in result.to_rows():
            name = str(row["model"]).replace(" ", "_")
            for key, value in row.items():
                if key in ("model", "baseline") or not isinstance(value, (int, float, np.floating)) or not np.isfinite(float(value)):
                    continue
                ml.log_metric("%s/%s" % (name, key), float(value))
        ml.log_text(result.table(), "benchmark_table.txt")
        return run.info.run_id
