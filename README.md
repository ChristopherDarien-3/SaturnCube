# SaturnCube

**Build. Experiment. Compare.**

[![CI](https://github.com/ChristopherDarien-3/SaturnCube/actions/workflows/ci.yml/badge.svg)](https://github.com/ChristopherDarien-3/SaturnCube/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/saturncube.svg)](https://pypi.org/project/saturncube/)

SaturnCube is a PyTorch-native framework for experimenting with neural-network architectures through one consistent
`fit` / `predict` / `evaluate` interface. Switching architecture is a one-word change, comparing architectures is one call,
and the underlying PyTorch module is always reachable.

> **Status: v0.8, alpha, on PyPI.** `pip install saturncube` installs the latest release; this source tree is 0.8.8.
> The API may change between 0.x releases.

## Install

```bash no-run
pip install saturncube
```

To get the newest source instead of the latest release:

```bash no-run
pip install "https://github.com/ChristopherDarien-3/SaturnCube/archive/refs/heads/main.zip"
```

Requires Python 3.11+, `numpy` and `torch`. Without an NVIDIA GPU, install the small CPU build of PyTorch first
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`). Windows, Linux, CUDA and Colab notes are in the
[install guide](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/INSTALL.md).

## Quick start

This example makes its own data, so you can paste it into an empty file and run it:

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

Switching architecture is a one-word change:

```python
for name in ["mlp", "resnet", "kan"]:
    m = sc.create(name, seed=0).fit(X[:400], y[:400])
    print(name, m.evaluate(X[400:], y[400:])["accuracy"])
```

```text output
mlp 0.9800000190734863
resnet 0.9800000190734863
kan 0.9700000286102295
```

## Why SaturnCube?

Libraries like Keras, scikit-learn and PyCaret already make common models short to write. SaturnCube aims at a different
goal: a **consistent interface for architectures that normally live in different codebases and need different training
procedures**, with transparent defaults and full access to the underlying PyTorch objects. It is not trying to replace
PyTorch, TensorFlow or scikit-learn.

## What you can do with it

- **Try architectures on your data.** 97 models behind one interface: vector, image, sequence, attention, memory, graph,
  spiking and more. See the [model catalog](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/MODEL_CATALOG.md).
- **Compare them fairly.** `sc.benchmark` runs several seeds, adds baselines, reports paired differences and marks the ones
  that are within noise.
- **Compose your own architecture.** `sc.Architecture` stacks blocks and checks the stack before training; `sc.register_block`
  adds your own.
- **Verify models.** Sentinel runs simulations on models and reports what it observed, including what it did not check.

## Tutorials

Each tutorial's code is run by the project's tests, and the printed results come from a real run.

1. [Your first neural network](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/01-first-network.md)
2. [Comparing architectures](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/02-comparing-architectures.md)
3. [Build your own architecture](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/03-build-your-own-architecture.md)
4. [Reproducible experiments](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/04-reproducible-experiments.md)
5. [Verify your models with Sentinel](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/05-verify-your-models.md)
6. [Training diagnostics](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/06-training-diagnostics.md)
7. [A model of your own](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/07-custom-model.md)
8. [A complete experiment on a real dataset](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/tutorials/08-real-dataset-experiment.md)

## Documentation

[Install](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/INSTALL.md) ·
[Troubleshooting](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/TROUBLESHOOTING.md) ·
[Usage](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/usage.md) ·
[Your own data](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/data.md) ·
[Benchmarking, calibration and validation](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/benchmarking.md) ·
[Text](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/text.md) ·
[Model families](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/families.md) ·
[Architecture builder](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/ARCHITECTURE.md) ·
[Language models](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/LANGUAGE_MODELS.md) ·
[Training diagnostics](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/TRAINING_DIAGNOSTICS.md) ·
[Sentinel](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/SENTINEL.md) ·
[Benchmarks](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/BENCHMARKS.md) ·
[Compatibility](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/COMPATIBILITY.md) ·
[Roadmap](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/ROADMAP.md)

## Known limits

- Alpha: the API may change, and the evidence so far comes from small synthetic and bundled datasets. See
  [results, design notes and known limitations](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/guide/limits.md).
- Tested on Linux with Python 3.12 and, in continuous integration, on Ubuntu with Python 3.11 to 3.14 on CPU. A Windows import failure
  was found and fixed, but no run on Windows exists yet; macOS and GPUs are not tested either
  ([compatibility](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/COMPATIBILITY.md)).
- Stacking blocks with `sc.Architecture` is not automatically better than a single block; in the project's own benchmark no
  stack beat its best single block.
- `load()` unpickles files, so only load model files you trust
  ([security note](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/SECURITY.md)).

## Contributing and citing

Contributions are welcome; start with
[CONTRIBUTING.md](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/CONTRIBUTING.md). To cite SaturnCube, see
[CITATION.cff](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/CITATION.cff).
