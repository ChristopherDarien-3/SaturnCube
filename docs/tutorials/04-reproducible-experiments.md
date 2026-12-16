# Tutorial 4: Reproducible experiments

**Time:** about 15 seconds on a CPU. **You need:** SaturnCube and `scikit-learn` (`pip install scikit-learn`), whose bundled
breast-cancer dataset this page uses.

An experiment is only worth something if you (or someone else) can repeat it and trust the comparison. This page covers
seeds, baselines, repeated runs, keeping a record, and rows that must not be split apart.

## 1. The same seed gives the same result

```python
import json

import numpy as np
import saturncube as sc
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X, y = data.data.astype("float32"), data.target

a = sc.MLP(hidden=(16,), seed=7, epochs=20).fit(X[:400], y[:400])
b = sc.MLP(hidden=(16,), seed=7, epochs=20).fit(X[:400], y[:400])
print("identical predictions:", np.array_equal(a.predict_proba(X[400:]), b.predict_proba(X[400:])))
```

```text output
identical predictions: True
```

This holds on a CPU with the same SaturnCube and PyTorch versions. Results on a GPU, or with other versions, can differ in
the last digits, so write the versions down (step 3).

## 2. A fair comparison: several seeds and baselines

```python
models = {"mlp": ("mlp", {"hidden": (16,)}), "resnet": "resnet", "kan": "kan"}
res = sc.benchmark(models, X, y, seeds=5, epochs=30)
```

```text output
SaturnCube benchmark: classification, 569 rows, 5 seeds
split: random rows, NOT grouped (train 341 / val 86 / test 142 rows). If rows share a source (patches of one image, repeated measurements) pass groups= or scores may be inflated; for time series use split='walk_forward'.
largest class = 62.7% of all rows

model                                       accuracy  balanced_accuracy           log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  -----------------  ----------------  -----  ---
kan                                    0.973 ± 0.013      0.970 ± 0.012   0.1117 ± 0.05879  +0.006 ± 0.009 ~   0.33  5/5
scaled logistic regression (baseline)  0.968 ± 0.014      0.961 ± 0.016  0.09596 ± 0.03189                 -   0.00  5/5
mlp                                    0.966 ± 0.016      0.960 ± 0.016   0.1021 ± 0.03142  -0.001 ± 0.006 ~   0.08  5/5
resnet                                 0.966 ± 0.009      0.962 ± 0.011   0.2423 ± 0.05582  -0.001 ± 0.012 ~   0.52  5/5
class prior (baseline)                 0.627 ± 0.000      0.500 ± 0.000  0.6607 ± 1.36e-16                 -   0.00  5/5

std is over seeds (each seed changes the split and the model initialisation)
~ = difference within noise (|mean| <= std of the paired difference)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

Read the table as in [Tutorial 2](02-comparing-architectures.md). The important question is whether any neural model beats the
**scaled logistic regression** row by more than its noise.

## 3. Keep a record

```python
rows = res.to_rows()
print(sorted(rows[0]))
record = {"saturncube": sc.__version__, "seeds": 5, "epochs": 30, "rows": rows}
with open("experiment_record.json", "w") as f:
    json.dump(record, f, indent=2, default=float)
```

```text output
['accuracy_mean', 'accuracy_std', 'balanced_accuracy_mean', 'balanced_accuracy_std', 'baseline', 'brier_mean', 'brier_std', 'delta_mean', 'delta_std', 'ece_mean', 'ece_std', 'fit_seconds', 'log_loss_mean', 'log_loss_std', 'macro_f1_mean', 'macro_f1_std', 'model', 'n_ok', 'n_runs', 'n_seeds']
```

`to_rows()` gives one dictionary per model with the means, spreads, paired differences and fit time. Saving it with the
library version and the settings means that a result in a paper or a README can be traced back to a run.

## 4. Rows that belong together must stay together

By default rows are split at random, which is wrong when several rows come from one source (patches of one image, repeated
measurements of one patient): near-copies end up on both sides of the split and the score is inflated. Pass `groups=` and
whole groups go to one side:

```python
groups = np.repeat(np.arange(len(X) // 5 + 1), 5)[:len(X)]   # pretend every 5 consecutive rows share a source
res_grouped = sc.benchmark({"mlp": "mlp"}, X, y, seeds=3, epochs=20, groups=groups)
```

```text output
SaturnCube benchmark: classification, 569 rows, 3 seeds
split: group-disjoint over 114 groups; per seed about train 340 / val 85 / test 144 rows
largest class = 62.7% of all rows

model                                       accuracy  balanced_accuracy          log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  ----------------  ----------------  -----  ---
scaled logistic regression (baseline)  0.972 ± 0.007      0.966 ± 0.006  0.1115 ± 0.01729                 -   0.00  3/3
mlp                                    0.968 ± 0.004      0.960 ± 0.003  0.2056 ± 0.08135  -0.005 ± 0.008 ~   0.09  3/3
class prior (baseline)                 0.623 ± 0.060      0.500 ± 0.000  0.6645 ± 0.03324                 -   0.00  3/3

std is over seeds (each seed changes the split and the model initialisation)
~ = difference within noise (|mean| <= std of the paired difference)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

The line about the split now says `group-disjoint`. For data in time order use `split="walk_forward"` instead, which trains on
the past and tests on the future (see [Benchmarking, calibration and validation](../guide/benchmarking.md)).

## What to take away

- Always compare against a baseline and look at the spread over seeds before believing a difference.
- In our run no neural model beats the scaled logistic regression by more than noise: every `vs best baseline` entry has a
  `~`. On a small, easy tabular problem that is common, and it is worth knowing before you build something bigger.
- Accuracy is not the whole story: in the same run `resnet` has about the same accuracy as the baseline but a log loss of
  0.24 against the baseline's 0.096, so its probabilities are less trustworthy. Look at more than one column.
- Record the settings, the seeds and the versions next to every number you report.

## Next

[Tutorial 5](05-verify-your-models.md) shows how to check that a model behaves sensibly, with Sentinel.
