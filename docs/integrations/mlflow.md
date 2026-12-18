# MLflow

Optional integration: `pip install "saturncube[mlflow]"`.

MLflow records experiments; SaturnCube integrates with it without depending on it. `import saturncube` never imports it, and a missing package raises an `ImportError` naming the extra.

```python
import saturncube as sc

model.fit(X, y, callbacks=[sc.MLflowCallback(experiment="iris", run_name="mlp")])

res = sc.benchmark(["mlp", "resnet", "kan"], X, y, seeds=10)
sc.mlflow.log_benchmark(res, experiment="iris")
```

## Training callbacks

`fit(..., callbacks=[...])` accepts any object with `on_train_begin(model)`, `on_epoch_end(model, epoch, logs)` and `on_train_end(model)` (subclass `sc.TrainingCallback`). `logs` holds `{"loss", "val_loss"}` for `fit` and `{"loss", "lr", "grad_norm"}` at the logging points of `fit_lm`. The end hook also runs when training diverges.

`MLflowCallback(experiment=None, run_name=None, tags=None, log_report=True)` starts one run, logs the model's settings as parameters, every epoch's metrics, and at the end the `TrainingReport` (text and JSON) plus the parameter count.

`sc.mlflow.log_benchmark(result, experiment=None, run_name=None)` records a whole `sc.benchmark` as one run: per model and metric the mean, spread, paired delta and fit time as metrics, the benchmark settings as parameters, and the printed table as an artifact.

Logging is explicit (`mlflow.log_*`), not `mlflow.pytorch.autolog`, which targets PyTorch Lightning rather than SaturnCube's own trainer.

## Verified and not verified

Verified on Windows, Python 3.14, MLflow 3.18: the callback mechanism (begin, one call per epoch with the right logs, end - including after a divergence), the clear dependency error, and a real local tracking run (SQLite store, no server) in which a training run and a whole `sc.benchmark` were logged and found again with `mlflow.search_runs`. MLflow 3 refuses the plain filesystem store by default, so use `mlflow.set_tracking_uri("sqlite:///mlflow.db")` (or opt in with `MLFLOW_ALLOW_FILE_STORE=true`). Not verified: a remote MLflow server, and Python 3.9 to 3.11.
