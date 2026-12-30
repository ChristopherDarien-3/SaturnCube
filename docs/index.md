# SaturnCube

![SaturnCube logo: a cube inside a ringed planet](assets/logo.png)

**Build. Experiment. Compare.**

SaturnCube is a PyTorch-native framework for experimenting with neural-network architectures through one consistent
`fit` / `predict` / `evaluate` interface. Switching architecture is a one-word change, comparing architectures is one call,
and you can always reach the underlying PyTorch module.

> **Status: v0.9, alpha, on PyPI.** `pip install saturncube` installs the latest release; this source tree is 0.9.8.
> The API may change between 0.x releases.

## Quick start

```bash no-run
pip install saturncube
```

```python
import numpy as np
import saturncube as sc

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 8)).astype("float32")
y = (X[:, 0] + X[:, 1] > 0).astype("int64")

model = sc.MLP(hidden=(32, 16), seed=42)
model.fit(X[:400], y[:400])
print(model.evaluate(X[400:], y[400:]))
```

```text output
{'loss': 0.09338706731796265, 'accuracy': 0.9800000190734863}
```

The example makes its own data, so you can paste it into an empty file and run it. Next:
[Tutorial 1: Your first neural network](tutorials/01-first-network.md).

## What you can do with it

| You want to | Use | Learn more |
|---|---|---|
| Try an architecture on your data | `sc.MLP`, `sc.create("kan")`, ... one `fit`/`predict`/`evaluate` interface | [Tutorial 1](tutorials/01-first-network.md), [Model catalog](MODEL_CATALOG.md) |
| Compare architectures fairly | `sc.benchmark`: seeds, baselines, paired differences | [Tutorial 2](tutorials/02-comparing-architectures.md), [Benchmarking](guide/benchmarking.md) |
| Compose your own architecture | `sc.Architecture` and `sc.register_block` | [Tutorial 3](tutorials/03-build-your-own-architecture.md), [Architecture builder](ARCHITECTURE.md) |
| Make an experiment repeatable | seeds, records, grouped and walk-forward splits | [Tutorial 4](tutorials/04-reproducible-experiments.md) |
| See what happened during training | `model.training_report()`, gradient clipping, divergence errors | [Training diagnostics](TRAINING_DIAGNOSTICS.md) |
| Check that a model behaves sensibly | Sentinel | [Tutorial 5](tutorials/05-verify-your-models.md), [Sentinel](SENTINEL.md) |
| Prepare your own tables and text | data helpers, `sc.TextModel` | [Data](guide/data.md), [Text](guide/text.md) |

## How to read the results honestly

Every comparison in these docs shows the spread over seeds and a baseline, and marks differences that are within noise. Where
SaturnCube's own experiments showed no gain (for example, stacking blocks), the docs say so. See
[Benchmarks](BENCHMARKS.md), [Results, design notes and known limitations](guide/limits.md) and the
[compatibility matrix](COMPATIBILITY.md) for what has and has not been tested.

## Documentation map

- **Start:** [Install](INSTALL.md) · [Learning paths](learning-paths.md) · [Troubleshooting](TROUBLESHOOTING.md)
- **Guides:** [Usage](guide/usage.md) · [Data](guide/data.md) · [Benchmarking, calibration and validation](guide/benchmarking.md) ·
  [Text](guide/text.md) · [Model families](guide/families.md)
- **Reference:** [Model catalog](MODEL_CATALOG.md) · [API reference](API.md) · [Architecture builder](ARCHITECTURE.md) ·
  [Language models](LANGUAGE_MODELS.md) · [Training diagnostics](TRAINING_DIAGNOSTICS.md) · [Sentinel](SENTINEL.md) ·
  [Tuning notes](TUNING.md) · [Convolutional sequence models](CONV_SEQUENCE.md) · [Code maps](diagrams/index.html)
- **Project:** [Benchmarks](BENCHMARKS.md) · [Compatibility](COMPATIBILITY.md) · [Roadmap](ROADMAP.md) ·
  [Contributing](CONTRIBUTING.md)
