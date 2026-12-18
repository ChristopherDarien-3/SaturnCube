# Tutorial 8: A complete experiment on a real dataset

**Time:** about 30 seconds on a CPU. **You need:** SaturnCube and `scikit-learn` (`pip install scikit-learn`); its bundled breast-cancer dataset ships with scikit-learn, so nothing is downloaded.

This page runs the whole loop once: load real measurements, let the data module inspect and prepare them, compare models with `sc.benchmark`, check probabilities with calibration, and write down what happened - including what did not work.

## 1. Load and inspect

```python
import json

import numpy as np
import saturncube as sc
from sklearn.datasets import load_breast_cancer

raw = load_breast_cancer()
columns = np.column_stack([raw.data, raw.target])
data = sc.load_dataset(columns, names=list(raw.feature_names) + ["malignant"], target="malignant")
print(data.report())
```

```text output
Dataset: 569 rows x 31 columns (source: array)
Target: malignant -> classification, 2 classes: 0=212, 1=357

column                   kind        missing  unique  plan
mean radius              numeric        0.0%     456  standardize
mean texture             numeric        0.0%     479  standardize
mean perimeter           numeric        0.0%     522  standardize
mean area                numeric        0.0%     539  standardize
mean smoothness          numeric        0.0%     474  standardize
mean compactness         numeric        0.0%     537  standardize
mean concavity           numeric        0.0%     537  standardize
mean concave points      numeric        0.0%     542  standardize
mean symmetry            numeric        0.0%     432  standardize
mean fractal dimension   numeric        0.0%     499  standardize
radius error             numeric        0.0%     540  standardize
texture error            numeric        0.0%     519  standardize
perimeter error          numeric        0.0%     533  standardize
area error               numeric        0.0%     528  standardize
smoothness error         numeric        0.0%     547  standardize
compactness error        numeric        0.0%     541  standardize
concavity error          numeric        0.0%     533  standardize
concave points error     numeric        0.0%     507  standardize
symmetry error           numeric        0.0%     498  standardize
fractal dimension error  numeric        0.0%     545  standardize
worst radius             numeric        0.0%     457  standardize
worst texture            numeric        0.0%     511  standardize
worst perimeter          numeric        0.0%     514  standardize
worst area               numeric        0.0%     544  standardize
worst smoothness         numeric        0.0%     411  standardize
worst compactness        numeric        0.0%     529  standardize
worst concavity          numeric        0.0%     539  standardize
worst concave points     numeric        0.0%     492  standardize
worst symmetry           numeric        0.0%     500  standardize
worst fractal dimension  numeric        0.0%     535  standardize
malignant                target         0.0%       2  classification, labels encoded as 0..k-1

Warnings:
  - task inferred as classification from the target values (override with task=...)
```

The report lists what was detected and what will be done to each column. Nothing is changed silently.

## 2. Prepare the data

```python
prepared = data.prepare(test_size=0.25, val_size=0.15, seed=0)
print(prepared)
print("task:", prepared.task, "| classes:", prepared.classes_, "| features:", prepared.n_features)
```

```text output
Prepared(kind='tabular', task='classification', shapes={'train': (341, 30), 'val': (86, 30), 'test': (142, 30)})
task: classification | classes: [0 1] | features: 30
```

The split is stratified, and every statistic (imputation, scaling, categories) is fitted on the training rows only. `prepared.save("pipeline.json")` keeps that preprocessing for later rows.

## 3. Compare models fairly

```python
models = {"mlp": ("mlp", {"hidden": (32, 16)}), "resnet": "resnet", "random_forest": "random_forest"}
res = sc.benchmark(models, prepared.X_train, prepared.y_train, seeds=3, epochs=15)
```

```text output
SaturnCube benchmark: classification, 341 rows, 3 seeds
split: random rows, NOT grouped (train 204 / val 51 / test 86 rows). If rows share a source (patches of one image, repeated measurements) pass groups= or scores may be inflated; for time series use split='walk_forward'.
largest class = 62.8% of all rows

model                                       accuracy  balanced_accuracy           log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  -----------------  ----------------  -----  ---
mlp                                    0.977 ± 0.000      0.973 ± 0.004  0.07297 ± 0.02593  +0.008 ± 0.018 ~   0.09  3/3
scaled logistic regression (baseline)  0.969 ± 0.018      0.963 ± 0.019   0.07937 ± 0.0286                 -   0.02  3/3
resnet                                 0.965 ± 0.012      0.959 ± 0.014   0.1554 ± 0.08466  -0.004 ± 0.007 ~   0.37  3/3
random_forest                          0.957 ± 0.034      0.951 ± 0.030   0.1215 ± 0.04633  -0.012 ± 0.023 ~   0.24  3/3
class prior (baseline)                 0.628 ± 0.000      0.500 ± 0.000  0.6601 ± 7.85e-17                 -   0.00  3/3

std is over seeds (each seed changes the split and the model initialisation)
~ = difference within noise (|mean| <= std of the paired difference)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

Read the `~` marks: a difference within noise is not a win. The two baseline rows (a scaled logistic regression and a class-prior model) are added automatically.

## 4. Keep a record

```python
rows = res.to_rows()
record = {"saturncube": sc.__version__, "seeds": 3, "epochs": 15,
          "accuracy": {r["model"]: r["accuracy_mean"] for r in rows}}
print(json.dumps(record, indent=1, default=float))
```

```text output
{
 "saturncube": "0.8.2",
 "seeds": 3,
 "epochs": 15,
 "accuracy": {
  "mlp": 0.9767441860465116,
  "scaled logistic regression": 0.9689922480620154,
  "resnet": 0.9651162790697674,
  "random_forest": 0.9573643410852712,
  "class prior": 0.627906976744186
 }
}
```

## 5. Check the probabilities, not just the accuracy

```python
best = sc.MLP(hidden=(32, 16), seed=0, epochs=15).fit(prepared.X_train, prepared.y_train)
cal = sc.Calibrated("mlp", hidden=(32, 16), epochs=15, seed=0).fit(prepared.X_train, prepared.y_train,
                                                                  val_data=(prepared.X_val, prepared.y_val))
for name, m in (("mlp", best), ("calibrated", cal)):
    ev = m.evaluate(prepared.X_test, prepared.y_test)
    ll = sc.log_loss(prepared.y_test, m.predict_proba(prepared.X_test), classes=m.classes_)
    print("%-11s accuracy %.3f | log loss %.3f" % (name, ev["accuracy"], ll))
```

```text output
mlp         accuracy 0.986 | log loss 0.050
calibrated  accuracy 0.986 | log loss 0.057
```

A model can have the same accuracy as another and much worse log loss: that means it is confidently wrong more often. The `Calibrated` wrapper corrects the probabilities using the validation rows only.

## What to take away

- The workflow is always the same: inspect, prepare, compare with seeds and baselines, record, then look at probabilities.
- On this small, easy dataset the linear baseline is hard to beat, and that is a normal result worth writing down.
- One dataset with three seeds is a hint, not a general ranking.

## Next

Tutorial 5 shows how to check a model's behaviour with Sentinel, and [Training diagnostics](../TRAINING_DIAGNOSTICS.md) explains what to look at when training goes wrong.
