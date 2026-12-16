"""Benchmark suites: datasets and the models compared on them.

Suites marked `network=True` download their data (OpenML or scikit-learn's fetchers). They are defined and their code path is
tested with stand-in data, but they have NOT been run by the maintainers, so no results are published for them.
"""
from __future__ import annotations

import numpy as np

NEURAL = {"mlp": "mlp", "resnet": "resnet", "kan": "kan"}
CLASSICAL = {"decision_tree": "decision_tree", "naive_bayes": "naive_bayes", "random_forest": "random_forest"}


def _sk(name):
    import sklearn.datasets as d
    return getattr(d, name)


def _bundled(name, scale=1.0):
    def load():
        data = _sk(name)()
        return data.data.astype("float32") / scale, data.target
    return load


def _digits_images():
    X, y = _bundled("load_digits", 16.0)()
    return X.reshape(-1, 8, 8), y


def _openml(name):
    def load():
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name, version=1, as_frame=False, parser="auto")
        return (data.data.astype("float32") / 255.0), data.target.astype("int64")
    return load


def _california():
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing()
    return data.data.astype("float32"), data.target.astype("float32")


SUITES = {
    "iris": dict(title="Iris", task="classification", load=_bundled("load_iris"), models={**NEURAL, **CLASSICAL}, network=False,
                 source="scikit-learn bundled dataset (150 rows, 4 features, 3 classes)"),
    "wine": dict(title="Wine", task="classification", load=_bundled("load_wine"), models={**NEURAL, **CLASSICAL}, network=False,
                 source="scikit-learn bundled dataset (178 rows, 13 features, 3 classes)"),
    "breast_cancer": dict(title="Breast cancer", task="classification", load=_bundled("load_breast_cancer"), models={**NEURAL, **CLASSICAL},
                          network=False, source="scikit-learn bundled dataset (569 rows, 30 features, 2 classes)"),
    "digits": dict(title="Digits (flat pixels)", task="classification", load=_bundled("load_digits", 16.0), models={**NEURAL, **CLASSICAL},
                   network=False, source="scikit-learn bundled dataset (1797 rows, 64 pixel features, 10 classes)"),
    "digits_images": dict(title="Digits (8x8 images)", task="classification", load=_digits_images, models={"cnn": "cnn"}, network=False,
                          source="the same digits as 8x8 images (1797 rows, 10 classes)"),
    "diabetes": dict(title="Diabetes (regression)", task="regression", load=_bundled("load_diabetes"), models=dict(NEURAL), network=False,
                     source="scikit-learn bundled dataset (442 rows, 10 features, a numeric disease-progression target)"),
    "mnist": dict(title="MNIST", task="classification", load=_openml("mnist_784"), models={"mlp": "mlp", "resnet": "resnet"}, network=True,
                  source="OpenML mnist_784 (70,000 rows of 784 pixels); needs a download"),
    "fashion_mnist": dict(title="Fashion-MNIST", task="classification", load=_openml("Fashion-MNIST"), models={"mlp": "mlp", "resnet": "resnet"},
                          network=True, source="OpenML Fashion-MNIST (70,000 rows of 784 pixels); needs a download"),
    "california_housing": dict(title="California housing (regression)", task="regression", load=_california, models=dict(NEURAL), network=True,
                               source="scikit-learn fetch_california_housing (20,640 rows); needs a download"),
}

DEFAULT_SUITES = [k for k, v in SUITES.items() if not v["network"]]
