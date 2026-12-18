# Tutorial 7: A model of your own

**Time:** about 10 seconds on a CPU. **You need:** SaturnCube installed (see [Install](../INSTALL.md)).

Every SaturnCube model is a small Python class around a `torch.nn.Module`. You can write your own in the same way and it gets the whole interface for free: `fit`, `predict`, `predict_proba`, `evaluate`, `save`, `load`, early stopping, `sc.benchmark`, and `model.module`. This page builds a gated MLP.

## 1. Some data

```python
import numpy as np
import torch
import torch.nn as nn
import saturncube as sc

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 8)).astype("float32")
y = ((X[:, 0] * X[:, 1] > 0).astype(int) + (X[:, 2] > 0.5).astype(int))    # 3 nonlinear classes
X_train, X_test, y_train, y_test = X[:450], X[450:], y[:450], y[450:]
```

## 2. The raw module and the model class

The module does the maths. The model stores its settings, implements `build(d_in, d_out)` and calls `super().__init__(**kw)` so the shared training options work.

```python
class GatedNet(nn.Module):
    def __init__(self, d_in, d_out, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.gate = nn.Linear(width, width)
        self.head = nn.Linear(width, d_out)

    def forward(self, x):
        h = self.body(x)
        return self.head(h * torch.sigmoid(self.gate(h)))     # the gate re-weights the hidden features


class GatedMLP(sc.BaseModel):
    """A gated MLP: a learned gate re-weights the hidden features before the head."""
    def __init__(self, width=32, **kw):
        super().__init__(**kw)
        self.width = width

    def build(self, d_in, d_out):
        return GatedNet(d_in, d_out, self.width)
```

## 3. The whole interface works

```python
m = GatedMLP(width=32, epochs=40, seed=0).fit(X_train, y_train)
print(m.evaluate(X_test, y_test))
print(m)
print("parameters:", m.n_params, "| module type:", type(m.module).__name__)
```

```text output
{'loss': 0.3752348721027374, 'accuracy': 0.8666666746139526}
GatedMLP(task=classification, input_dim=8, output_dim=3, params=2499)
parameters: 2499 | module type: GatedNet
```

`fit` inferred classification from the integer labels, standardised the inputs, built the module lazily on the first call, and trained it with Adam. `patience`, `val_data`, `clip_grad_norm` and the other shared options are available because the class went through `BaseModel.__init__`.

## 4. Save, load, and use it like any other model

```python
m.save("gated.pt")
back = GatedMLP.load("gated.pt")
print("same predictions after load:", np.array_equal(back.predict(X_test), m.predict(X_test)))
print("probabilities:", m.predict_proba(X_test[:2]).round(3).tolist())
```

```text output
same predictions after load: True
probabilities: [[0.19499999284744263, 0.8050000071525574, 0.0], [0.003000000026077032, 0.9950000047683716, 0.0020000000949949026]]
```

```python
res = sc.benchmark({"gated": lambda seed: GatedMLP(width=32, seed=seed), "mlp": "mlp"}, X, y, seeds=2, epochs=20, show=False)
rows = {r["model"]: r for r in res.to_rows()}
print({k: round(v["accuracy_mean"], 3) for k, v in rows.items()})
print("paired difference gated - mlp:", [round(a - b, 3) for a, b in zip(res.scores["gated"]["accuracy"], res.scores["mlp"]["accuracy"])])
```

```text output
{'mlp': 0.79, 'gated': 0.7, 'class prior': 0.493, 'scaled logistic regression': 0.45}
paired difference gated - mlp: [np.float64(-0.107), np.float64(-0.073)]
```

A model class can be passed wherever a registry name can (`sc.benchmark`, wrappers such as `sc.SeedEnsemble(GatedMLP)`).

## 5. Give it a name (optional)

Registering the class adds it to `sc.create` and the model catalog. This changes the global registry, so the block is shown here but not run on this page:

```python no-run
@sc.register("gated_mlp")
class GatedMLP(sc.BaseModel):
    """A gated MLP: a learned gate re-weights the hidden features before the head."""
    ...

sc.create("gated_mlp", width=64).fit(X, y)
```

A registered class needs its own docstring (a test enforces it) and `python scripts/update_catalog.py` refreshes the catalog.

## What to take away

- Subclass `BaseModel`, implement `build`, and the shared trainer, persistence, metrics and benchmark integration come along.
- The raw PyTorch module stays reachable at `model.module`, so you never lose control.
- Register a class only when a name is useful: passing the class directly already works everywhere.

## Next

[Tutorial 8](08-real-dataset-experiment.md) runs a complete experiment on a real dataset.
