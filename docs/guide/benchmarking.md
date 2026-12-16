# Benchmarking, calibration and validation

How to compare models fairly, get trustworthy probabilities, validate time series without leakage, and average over seeds.

## Comparing models fairly

`sc.benchmark` runs several models on the same splits, repeats that over seeds, adds baselines and prints one table.

```python
import saturncube as sc

result = sc.benchmark(["mlp", "random_forest", "kan"], X, y, groups=source_ids, seeds=5)
print(result.to_rows()[0])      # raw numbers; also result.scores[model][metric] per seed, result.to_dataframe()
```

- **Grouped splits.** `groups` holds one id per row (image, patient, document, ...). Whole groups go to train, validation
  or test, so rows from one source never sit on both sides. Without `groups` the rows are split at random (stratified by
  class), and the table says so, because that can inflate scores when rows share a source.
- **Seeds.** Each seed changes the split and the model initialisation. The table reports mean ± std over seeds and, for
  each model, the paired difference to the best baseline; `~` marks a difference smaller than its own seed noise.
- **Baselines.** A class-prior baseline (it predicts the most frequent class and gives the training class frequencies as its
  probabilities; train mean for regression) and a standardised scikit-learn linear model (logistic or ridge regression)
  are added automatically; `baselines=False` turns them off. scikit-learn is optional (`pip install saturncube[bench]`);
  without it only the first baseline runs and the table says so.
- **Probability metrics.** For classifiers with `predict_proba` the table adds `log_loss`, and `brier` and `ece` are in
  `result.scores`; rank by any of them with `metric="log_loss"` (lower is better; a model with no `predict_proba` scores n/a).
  `result.reliability("mlp")` is the pooled calibration table. Accuracy can look fine while the probabilities are not: see
  the example below.
- **Time series.** `split="walk_forward"` runs forward-chaining folds with a purge gap instead of random splits; see
  "Time series" below.
- **Same data for everyone.** Every model and baseline trains on the same training rows, and the test rows are never
  passed to `fit()`. The validation part goes to `fit(val_data=...)` for models that accept it, so `patience=` (including the regression default) works inside `sc.benchmark` using that split. For regression, models
  are trained on a standardised target and scored on the original scale.
- **Failures are recorded, not hidden.** A model that raises on a seed shows up in the table's notes; a misspelled name
  raises immediately. Models can be given as registry names, `(name, kwargs)`, classes, `{label: ...}` dicts, or a
  function `seed -> fresh model`.

Output on a synthetic problem built so that labels cannot be learned across groups (40 groups of 25 rows, each group
a tight cluster, labels unrelated to the clusters). A random-row split of the same data gives `random_forest`
1.00 accuracy because it memorises the clusters; the grouped split gives 0.50, which is the honest number. The `log_loss`
column shows the other half of the story: the `mlp` is right 64% of the time on unseen groups, but its log loss (4.05) is far
worse than the class prior's (0.71), because it is confidently wrong:

```text
SaturnCube benchmark: classification, 1000 rows, 3 seeds
split: group-disjoint over 40 groups; per seed about train 600 / val 150 / test 250 rows
largest class = 50.0% of all rows

model                                       accuracy  balanced_accuracy         log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  ---------------  ----------------  -----  ---
mlp                                    0.636 ± 0.200      0.636 ± 0.200    4.051 ± 2.912  +0.033 ± 0.344 ~   0.44  3/3
scaled logistic regression (baseline)  0.603 ± 0.176      0.603 ± 0.176  0.9424 ± 0.1059                 -   0.01  3/3
naive_bayes                            0.581 ± 0.155      0.581 ± 0.155  0.9091 ± 0.0113  -0.021 ± 0.156 ~   0.00  3/3
class prior (baseline)                 0.500 ± 0.000      0.500 ± 0.000  0.7133 ± 0.0105                 -   0.00  3/3
random_forest                          0.497 ± 0.096      0.497 ± 0.096   1.103 ± 0.3251  -0.105 ± 0.200 ~   0.10  3/3

std is over seeds (each seed changes the split and the model initialisation)
~ = difference within noise (|mean| <= std of the paired difference)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

## Probabilities and calibration

Accuracy says how often the top class is right; it says nothing about whether "80% sure" means 80%. These tools measure and
repair the probabilities.

```python
import saturncube as sc

sc.log_loss(y, proba, classes=model.classes_)               # lower is better; a constant guess scores the label entropy
sc.brier_score(y, proba, classes=model.classes_)            # 0 = perfect, (k-1)/k for a uniform guess
sc.expected_calibration_error(y, proba, classes=model.classes_)
print(sc.format_reliability(sc.reliability_table(y, proba, classes=model.classes_)))

cal = sc.Calibrated("mlp", epochs=40).fit(X_train, y_train, val_data=(X_val, y_val))
cal.predict_proba(X_test); cal.evaluate(X_test, y_test)     # accuracy, log_loss, brier, ece

model = sc.create("mlp", class_weight="balanced")           # also {label: weight} or one weight per class
```

- **`Calibrated`** trains the wrapped model on the training rows, then fits two corrections on the *validation* rows only. The
  prior-shift correction reweights the probabilities by `validation class frequency / training class frequency`
  (`sc.PriorShift`, one pseudo-count per class so a missing class does not become zero), which is exact when only the class
  frequencies changed between the periods. Temperature scaling (`sc.TemperatureScaler`) divides the log-probabilities by a
  temperature fitted to minimise validation log loss: it softens over-confident and sharpens under-confident
  probabilities and never changes the predicted class. It wraps any registered classifier, including `SeedEnsemble`
  (`sc.Calibrated("seed_ensemble", model="mlp", n=5)`), and inside `sc.benchmark` it receives the harness's validation rows.
- **`class_weight`** (`None`, `"balanced"` = n / (k · count), a `{label: weight}` dict, or one weight per class) reweights the
  cross-entropy loss, which raises minority-class recall at some cost in precision. It applies to models that train with the
  standard cross-entropy; a model with its own loss (for example `elm`, the metric learners) warns that it is ignored. The
  weights are fixed at the first fit and are saved with the model. `Calibrated` takes them into account when it estimates
  the effective training prior.
- **Limits.** The prior-shift correction assumes only the class frequencies changed (not how the features look within a
  class) and is only as good as the validation period is like deployment; small validation sets give noisy estimates.
  Temperature scaling cannot fix a model whose ranking is wrong. `expected_calibration_error` uses 10 equal-width bins on the
  top class and is biased upwards with few rows. Tested on synthetic data with known answers (exact Bayes correction,
  recovered planted temperatures), not on real data collections.

## Time series: walk-forward validation

Random splits let a model train on rows from the future of its test rows, and overlapping windows make neighbouring rows
near-copies. `split="walk_forward"` runs forward-chaining folds instead:

```python
# rows in time order; features look back 32 steps, labels look ahead 8: purge at least 32 + 8 - 1 rows
res = sc.benchmark(["mlp", "gru", "tcn"], X_windows, y, split="walk_forward", n_folds=5, purge=39, seeds=3)
print(res)               # mean ± std over folds
print(res.fold_table())  # every model in every fold: how results move across periods
```

```text
|<- train ->| purge |<- val ->| purge |<- test ->|        the test blocks are consecutive and cover the
                                                           last n_folds * test_size of the series
```

- **Folds, not seeds, are the unit.** Each fold's value is the mean over its seeds, and the table's std is across folds: the
  spread across periods. `test_size` and `val_size` are per fold (default 0.1 each); `sc.walk_forward_splits(n, ...)` returns the
  row positions if you want to use the folds yourself.
- **`purge`** drops rows before the validation block and before the test block. If a row's features look back `window` rows and
  its label looks ahead `horizon` rows, use `purge >= window + horizon - 1`, otherwise the last training rows share bars with
  the first test rows. **`embargo`** additionally drops rows right after each earlier test block from later folds' training
  sets (a conservative extra on top of purge). **`window=k`** makes the training window rolling (the last `k` rows) instead
  of expanding.
- **Order.** Rows are taken in the order given; `time=` sorts them first and reports indices into your original arrays. Groups
  cannot be combined with walk-forward. For classification the first training window must contain every class.
- **Not handled for you:** `benchmark` takes arrays, so anything computed from the whole series before the call (your own
  scaling, labels built from future bars, indicator warm-ups) can still leak the future into the folds. The models standardise
  inputs using their training rows only.

## Seed ensembles

```python
ens = sc.SeedEnsemble("mlp", n=5, seed=0, epochs=40).fit(X_train, y_train, val_data=(X_val, y_val))
ens.predict_proba(X_test)      # the mean of the five members' probabilities
ens.disagreement(X_test)       # per row: how much the members disagree
```

`SeedEnsemble` trains `n` copies of one model that differ only in their seed (derived from `seed` with numpy's `SeedSequence`, so
they are independent and reproducible) and averages them. For classifiers the log loss of the averaged probabilities can never
exceed the average of the members' log losses (Jensen's inequality), which is tested on real networks. `average="geometric"`
averages log-probabilities instead; regression averages the predictions. `disagreement` is the root-mean-square over classes
of the spread of each class probability across members (classification) or the std of the prediction (regression). It costs
`n` times the training time, needs a model whose training depends on a seed (it refuses `naive_bayes`), passes `val_data` and
`epochs` to members that accept them, and works as a model inside `sc.benchmark`
(`("seed_ensemble", {"model": "mlp", "n": 5})`).
