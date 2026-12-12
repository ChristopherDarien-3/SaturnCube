"""Build a stack with sc.Architecture, read its summary, and compare it with its own blocks using sc.benchmark.

    python examples/architecture_stack.py

The task is synthetic (a 5-step pattern at a random position). A stack is not automatically better than one block, so the
point of the comparison is to measure it; see docs/ARCHITECTURE.md for what has been measured so far.
"""
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # run from a clone without installing

import numpy as np

import saturncube as sc

warnings.filterwarnings("ignore")

rng = np.random.default_rng(0)
n, T = 400, 24
X = rng.normal(size=(n, T, 2)).astype("float32")
y = rng.integers(0, 2, n)
pattern = np.array([[1, 0], [2, 1], [3, 2], [2, 3], [1, 2]], dtype="float32")
for i in np.flatnonzero(y == 1):
    p = rng.integers(0, T - 5)
    X[i, p:p + 5] += pattern

print("blocks you can stack:", ", ".join(sc.available_blocks()), "\n")

stack = sc.Architecture(blocks=["tcn", "gru"], hidden=24, readout="max")
stack.summary()                                   # shapes and causality are measured on a dry run, before any training

# Mistakes are caught at construction. A bidirectional block is not causal, so it cannot be used for next-token training:
try:
    sc.Architecture(blocks=["tcn", "bigru"], hidden=24, vocab_size=10).fit(rng.integers(0, 10, (20, 12)))
except ValueError as e:
    print("\nrefused:", e)

print("\nstack against its own blocks (3 seeds, 25 epochs each):")
sc.benchmark({"gru": ("gru", {"hidden": 24}),
              "tcn (max pool)": ("tcn", {"hidden": 24, "readout": "max"}),
              "tcn + gru (max pool)": ("architecture", {"blocks": ["tcn", "gru"], "hidden": 24, "readout": "max"})},
             X, y, seeds=3, epochs=25)
