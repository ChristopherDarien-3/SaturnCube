"""Synthetic tasks behind docs/ARCHITECTURE.md: stacks built with sc.Architecture against their own single blocks.

    python scripts/bench_architecture.py [A] [F]    # writes ./architecture_bench.json and prints the tables

Task A (local motif): noise windows (n, T, 2); positives hold a 5-step motif at a random position, and a quarter of the
negatives hold the time-reversed motif as a distractor. Task F (ordered pair): two different 5-step motifs; positives
hold motif 1 and then motif 2 (at least 6 steps apart), negatives hold the same two motifs in the opposite order, so
neither motif alone is informative and the order is the whole signal. Every model has hidden size 32 and trains for 40
epochs on the same random stratified splits (5 seeds); the paired difference is against the best single block.
Known flaw of task F: the scaled logistic regression baseline scores 0.995, so the task does not test whether stacking
helps with order (the order of the two motifs must leak into where each one sits, though an adjacent-pair variant we
tried still gave a linear baseline 0.87 to 0.96, so we have not identified the cause). Kept as measured, not repaired.
"""
import json
import os
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # run from a clone without installing

import numpy as np

import saturncube as sc

warnings.filterwarnings("ignore")
M1 = np.array([[1, 0], [2, 1], [3, 2], [2, 3], [1, 2]], dtype=np.float32)
M2 = np.array([[-1, 2], [-2, 1], [-3, 0], [-2, -1], [-1, -2]], dtype=np.float32)


def task_a(n=600, T=32, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, T, 2)).astype(np.float32)
    y = r.integers(0, 2, n)
    for i in range(n):
        p = r.integers(0, T - 5)
        if y[i] == 1:
            X[i, p:p + 5] += M1
        elif r.random() < 0.25:
            X[i, p:p + 5] += M1[::-1]
    return X, y


def task_f(n=600, T=32, seed=1):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, T, 2)).astype(np.float32)
    y = r.integers(0, 2, n)
    for i in range(n):
        while True:  # two non-overlapping slots, at least 6 steps apart
            p, q = sorted(r.integers(0, T - 5, 2))
            if q - p >= 11:
                break
        first, second = (M1, M2) if y[i] == 1 else (M2, M1)
        X[i, p:p + 5] += first
        X[i, q:q + 5] += second
    return X, y


SPECS = {
    "gru": ("gru", {}),
    "tcn (max pool)": ("tcn", {"readout": "max"}),
    "cnn1d (max pool)": ("cnn1d", {"readout": "max"}),
    "architecture: tcn + gru (last step)": ("architecture", {"blocks": ["tcn", "gru"]}),
    "architecture: cnn1d + gru (last step)": ("architecture", {"blocks": ["cnn1d", "gru"]}),
    "architecture: tcn + gru (max pool)": ("architecture", {"blocks": ["tcn", "gru"], "readout": "max"}),
}
SINGLE = ["gru", "tcn (max pool)", "cnn1d (max pool)"]
TASKS = {"A": ("A: local motif at a random position (600 rows, T = 32)", task_a),
         "F": ("F: ordered pair of motifs, the order is the label (600 rows, T = 32)", task_f)}

if __name__ == "__main__":
    chosen = [a.upper() for a in sys.argv[1:]] or list(TASKS)
    out = json.load(open("architecture_bench.json")) if os.path.exists("architecture_bench.json") else {}
    params = {k: sc.create(n, hidden=32, **kw).prepare(2, 2, "classification").n_params for k, (n, kw) in SPECS.items()}
    for key in chosen:
        name, make = TASKS[key]
        X, y = make()
        res = sc.benchmark(SPECS, X, y, seeds=5, epochs=40, show=False)
        acc = {k: np.asarray(v["accuracy"]) for k, v in res.scores.items() if k in SPECS}
        best = max(SINGLE, key=lambda k: acc[k].mean())
        print("\n== task", name)
        print(res)
        print("parameters:", {k: v for k, v in params.items()})
        print("best single block: %s" % best)
        for k in SPECS:
            if k not in SINGLE:
                d = acc[k] - acc[best]
                print("  %-40s paired accuracy difference vs %s: %+.3f ± %.3f (std over 5 seeds)" % (k, best, d.mean(), d.std(ddof=1)))
        out[key] = {"name": name, "rows": res.to_rows(), "best_single": best, "params": params,
                    "scores": {k: {m: np.asarray(v).tolist() for m, v in d.items()} for k, d in res.scores.items()}}
        json.dump(out, open("architecture_bench.json", "w"), default=float)  # saved after every task
