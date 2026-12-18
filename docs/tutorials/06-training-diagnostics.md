# Tutorial 6: Training diagnostics

**Time:** about 15 seconds on a CPU. **You need:** SaturnCube installed (see [Install](../INSTALL.md)).

When a model trains badly, the question is *what happened during training*. SaturnCube records the losses and gradient norms of every run that trains by backpropagation, can clip gradients, and stops with a clear error when the loss turns into NaN or infinity. You will read a report, compare a clipped run, and catch a diverging one.

## 1. A normal run and its report

```python
import numpy as np
import saturncube as sc

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 8)).astype("float32")
y = (X[:, 0] + X[:, 1] > 0).astype("int64")

model = sc.MLP(seed=0, epochs=10).fit(X, y)
print(model.training_report())
```

```text output
Training report
---------------
Status:           ok
Epochs run:       10
Training loss:    first 0.6301, last 0.02428, lowest 0.02428
Gradient norm:    typical 0.2331, largest 0.6223, last epoch 0.1487 (50 steps)
```

The report is a `TrainingReport`: print it, index it (`report["loss_last"]`) or convert it with `.to_dict()`.

```python
report = model.training_report()
print("status:", report.status, "| epochs:", report["epochs_run"])
print("lowest training loss: %.4f" % report["loss_min"], "| gradient steps recorded:", report["grad_norm"]["steps"])
```

```text output
status: ok | epochs: 10
lowest training loss: 0.0243 | gradient steps recorded: 50
```

## 2. Clipping

`clip_grad_norm=1.0` rescales any gradient whose norm is larger than 1.0 down to 1.0 before the optimiser step. The report shows how many steps were clipped. Here the threshold is set low on purpose:

```python
plain = sc.MLP(seed=1, epochs=10).fit(X, y)
clipped = sc.MLP(seed=1, epochs=10, clip_grad_norm=0.3).fit(X, y)
for name, m in (("plain", plain), ("clipped at 0.3", clipped)):
    r = m.training_report()
    print("%-14s typical grad %.3f | largest %.3f | clipped steps %d | accuracy %.3f"
          % (name, r["grad_norm"]["typical"], r["grad_norm"]["max"], r["grad_norm"]["clipped_steps"],
             m.evaluate(X, y)["accuracy"]))
```

```text output
plain          typical grad 0.261 | largest 0.502 | clipped steps 0 | accuracy 0.997
clipped at 0.3 typical grad 0.253 | largest 0.501 | clipped steps 22 | accuracy 1.000
```

Clipping is not automatically better: it changes the update, and with Adam the effect is smaller than with SGD (Adam rescales gradients itself). Use it when a few steps have spikes much larger than the rest - the report tells you whether they do.

## 3. A diverging run is stopped and explained

When a batch loss becomes NaN or infinite, training raises instead of continuing with ruined weights:

```python
bad = rng.normal(size=(64, 4)).astype("float32")
target = (bad[:, 0] * 1000).astype("float32")
try:
    sc.MLP(seed=0, epochs=30, lr=1e8, optimizer="sgd", normalize=False).fit(bad, target)
except sc.TrainingDivergedError as e:
    print(str(e)[:150], "...")
```

```text output
training diverged: the loss became infinite at epoch 2, step 1 (the last finite batch loss was 8.73e+05). Things to try: a smaller learning rate (for  ...
```

The message names the epoch and step and suggests what to try (a smaller learning rate, clipping, checking the inputs). The report of the failed model still describes the run up to that point.

## 4. The same report for sequence models and stacks

```python
tokens = rng.integers(0, 10, size=(80, 12))
lm = sc.GRU(vocab_size=10, hidden=16, epochs=5, seed=0).fit(tokens)
Xs = rng.normal(size=(100, 6, 4)).astype("float32")
ys = (Xs[:, :, 0].mean(1) > 0).astype(int)
stack = sc.Architecture(blocks=["gru", "tcn"], hidden=8, epochs=3, seed=0).fit(Xs, ys)
for name, m in (("gru", lm), ("architecture", stack)):
    r = m.training_report()
    print(name, "|", r.status, "| steps:", r["grad_norm"]["steps"])
```

```text output
gru | ok | steps: 10
architecture | ok | steps: 6
```

Models that learn with their own rule instead of backpropagation record losses but no gradient norms, and the report says so.

## What to take away

- Read the report first: losses, gradient norms, clipped steps, observations. It tells you where to look, not why.
- Use clipping when the report shows spikes, not by default.
- A `TrainingDivergedError` is a diagnosis, not a crash: the message and the report point at the learning rate, the inputs or the architecture.

## Next

[Tutorial 7](07-custom-model.md) builds a model of your own.
