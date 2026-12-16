"""Does stacking many blocks make training unstable? The experiment behind docs/TRAINING_DIAGNOSTICS.md.

    python benchmarks/stack_depth.py long               # 1 and 3 blocks, 600 windows of 64 steps, 30 epochs (slow: Mamba is a Python loop)
    python benchmarks/stack_depth.py deep A|B|C         # 8 / 6 mixed / 12 blocks, 400 windows of 32 steps, 20 epochs

Single seed (0), hidden size 64, default learning rate, with and without clip_grad_norm=1.0. A pattern is hidden in noise; the label
says whether it is there. Results are one run each, not averages: they show what happened, not what usually happens.
"""
import sys
import time
import warnings

import numpy as np

import saturncube as sc

warnings.filterwarnings("ignore")


def make(n, T, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, T, d)).astype("float32")
    y = rng.integers(0, 2, n)
    pattern = np.array([[1, 0, 1, 0], [2, 1, 0, 1], [3, 2, 1, 0], [2, 3, 0, 1], [1, 2, 1, 0]], dtype="float32")
    for i in np.flatnonzero(y == 1):
        p = rng.integers(0, T - 5)
        X[i, p:p + 5] += pattern
    return X, y


def run(label, blocks, X, y, split, epochs):
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
    for kw in ({}, {"clip_grad_norm": 1.0}):
        t = time.time()
        try:
            m = sc.Architecture(blocks=blocks, hidden=64, readout="mean", epochs=epochs, seed=0, **kw).fit(Xtr, ytr)
            ev, r = m.evaluate(Xte, yte), m.training_report()
            g = r["grad_norm"]
            print("%-34s clip=%s: test loss %.3f acc %.3f | train last %.3f | grad typical %.3g max %.3g | %s | %ds"
                  % (label, kw.get("clip_grad_norm"), ev["loss"], ev["accuracy"], r["loss_last"], g["typical"], g["max"], r["status"], time.time() - t))
            for note in r["observations"]:
                print("      observation:", note)
        except Exception as e:
            print("%-34s clip=%s: %s: %s" % (label, kw.get("clip_grad_norm"), type(e).__name__, str(e)[:150]))


if __name__ == "__main__":
    setup = sys.argv[1] if len(sys.argv) > 1 else "deep"
    if setup == "long":
        X, y = make(600, 64)
        for label, blocks in {"sparse_attention x1": ["sparse_attention"],
                              "sparse_attention > mamba > sparse_attention": ["sparse_attention", "mamba", "sparse_attention"]}.items():
            run(label, blocks, X, y, 450, 30)
    else:
        X, y = make(400, 32)
        cfg = {"A": ("8 x transformer_encoder", ["transformer_encoder"] * 8), "B": ("(sparse_attention > mamba) x3", ["sparse_attention", "mamba"] * 3),
               "C": ("12 x transformer_encoder", ["transformer_encoder"] * 12)}[sys.argv[2]]
        run(cfg[0], cfg[1], X, y, 300, 20)
