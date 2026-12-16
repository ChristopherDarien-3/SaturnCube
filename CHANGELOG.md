# Changelog

## 0.8.0
- **Windows:** `import saturncube` no longer fails on Windows (the code sandbox imported the POSIX-only `resource` module at module level). The
  sandbox enforces only the wall-clock limit where CPU/memory/file-size limits are unavailable, warns about it, and refuses with `strict=True`;
  processes are killed with `taskkill /T`; source is written as UTF-8. Checked by emulation on Linux and by a new Sentinel portability check; no run
  on real Windows exists yet (see docs/COMPATIBILITY.md).
- **Block options:** `sc.describe_block(name)` lists a block's options; unknown options raise a clear `ValueError` naming the block with a
  suggestion (including names from other libraries such as `d_state`). `sc.create` and `sc.benchmark` now name the valid options instead of reporting
  `BaseModel.__init__() got an unexpected keyword argument`.
- **Training diagnostics:** `model.training_report()` (losses, gradient norms, clipping, observations), optional `clip_grad_norm=`, `track_gradients=`
  (on by default; measured cost about 4-23%, off restores the old speed), and `sc.TrainingDivergedError` when a loss becomes NaN or infinite. Default
  training results are bit-identical to before (checked on nine models). See docs/TRAINING_DIAGNOSTICS.md.
- **Fixed, found by the new divergence check:** `ContrastiveEmbedding` recorded a NaN loss on every epoch (`-inf * 0` in the SupCon loss) although
  training itself worked; the trained weights are identical before and after the fix.
- **Documentation restructured:** the README is now a short landing page (61 KB to 6 KB) with a verified quick start; the reference moved to docs/
  (install, troubleshooting, five tutorials, guides, model catalog, benchmarks, compatibility, contributing). `scripts/update_readme.py` is now
  `scripts/update_catalog.py` and writes docs/MODEL_CATALOG.md. Code in the documentation is executed by the tests (tests/test_docs_examples.py) and the
  printed outputs are filled from real runs (`scripts/fill_outputs.py`). A MkDocs Material site (`mkdocs.yml`, `docs` extra) and a Pages workflow were added.
- **Benchmarks:** `benchmarks/` (runner, suites, renderer) and docs/BENCHMARKS.md, generated from results on six bundled datasets (5 seeds, CPU) with
  baselines, fit time, parameters, memory and hardware; the neural models do not win everywhere and the page says so. MNIST, Fashion-MNIST and California
  housing are defined but were not run (they need a download).
- **GitHub files:** CONTRIBUTING.md, SECURITY.md, CITATION.cff, issue forms, a pull request template, a social preview image, an experimental
  Windows/macOS workflow (`platforms.yml`, never run), docs and Sentinel jobs in CI, and docs/MAINTAINERS.md (settings only the owner can change).
- **Sentinel:** new `training_diagnostics` scenario and a portability static check; `simulate` and `inspect` runs end `PASSED` (exit code 0) instead of
  `INCOMPLETE`; `VERIFIED` is reserved for runs of all three stages.
- **Sentinel** (`saturncube_sentinel`, console script `saturncube-sentinel`, docs/SENTINEL.md): verifies a repository from the outside by
  executing it: static checks, the repository's own tests, and simulation scenarios run in worker processes (a hang or a crash is
  recorded, not fatal), a report that lists what was NOT verified, rule-based failure diagnosis with an optional explainer hook,
  and regression tests generated from failures that reproduced. Not a sandbox and not an AI agent. `sentinel.json` holds its
  settings for this repository.
- Fixed, found by Sentinel: `fit` on an empty array now raises `ValueError("fit() needs at least one training row ...")` instead of a
  bare `ZeroDivisionError`; sequence models now refuse NaN or infinite inputs with the same clear `ValueError` as the other families.
- `sc.register_block` names a custom block so a saved `Architecture` can be loaded by name; `Architecture.save` refuses lambda and
  local-function blocks with a message naming the block (it used to fail with a `PicklingError`);
  `Architecture.to_config()` / `from_config()` give a JSON round trip.
- Every entry point (`sc.create`, `sc.benchmark`, `TextModel`, `auto_model`, wrappers) now raises the same "unknown model ... (did you
  mean ...?)" error from one helper.
- **`sc.Architecture`:** stack sequence blocks (`sc.available_blocks()`: RNNs, state-space models, convolutions, attention, ...)
  into one model with the usual `fit / predict / evaluate / save / load`. `validate=True` dry-runs the stack at construction,
  measures each block's output width and step count, probes causality, inserts a linear adapter where widths differ
  (`adapt=True`), refuses `readout="all"` after a fixed-length block and next-token training with a non-causal block, and
  `summary()` prints a per-block table. Custom blocks are functions `hidden -> nn.Module`. New registry entry `architecture`.
- `sc.create` with a misspelled name now suggests the closest registered names.
- docs/ARCHITECTURE.md and scripts/bench_architecture.py: what is checked, what is not, and a first benchmark. In it no stack
  beat its own best block on a local-motif task; the second task (ordered pair) turned out to be solvable by a linear
  baseline, so it says nothing about composition.
- **Probabilities and calibration:** `sc.log_loss`, `brier_score`, `expected_calibration_error`, `reliability_table` and
  `format_reliability`; `sc.PriorShift` (class-frequency correction estimated from labels), `sc.TemperatureScaler`, and
  `sc.Calibrated` (fits both on validation rows only, wraps any classifier). `class_weight=` (`"balanced"`, dict or list) for
  models that train with the standard cross-entropy; models with their own loss warn.
- **`sc.benchmark`:** `log_loss`, `brier` and `ece` as metrics (a `log_loss` column appears for classifiers with `predict_proba`),
  `result.reliability(model)`, stored test probabilities (`keep_predictions`). **Breaking:** the classification baseline is now
  labelled `class prior` (it was `majority class`) and gives the training class frequencies as probabilities, so its log loss is
  meaningful. `test_size` / `val_size` now default to `None` (0.25 / 0.15, or 0.1 / 0.1 for walk-forward). Failure notes say
  "runs", not "seeds".
- **Walk-forward validation:** `benchmark(..., split="walk_forward", n_folds, purge, embargo, window, time)`, `result.fold_table()`
  and `sc.walk_forward_splits`. With walk-forward the table's mean ± std is over folds (seeds are averaged within a fold).
- **`sc.SeedEnsemble`:** n seeds of one model averaged, with member probabilities and a disagreement measure.
- **`cnn1d` and `tcn`** in the sequence family (`(n, T, d)` or tokens), with `readout="max"` available for these two. `tcn` also does
  next-token prediction; `cnn1d` refuses it because it is not causal.
- New registry family `wrapper` (`calibrated`, `seed_ensemble`), shown in the generated README table. `base.resolve_model` accepts a
  registry name or a class.
- docs/CONV_SEQUENCE.md and scripts/bench_conv_vs_rnn.py: the benchmark behind the `cnn1d` / `tcn` claims. The scripts now run from
  a clone without installing the package.
- **Behaviour change:** `patience` now defaults to `"auto"`: 10 for regression, off for classification. Regression fits that used to
  run all `epochs` now hold out `val_split` (10%) of the training rows and may stop early with the best weights restored. The
  automatic default needs at least 20 held-out rows (`AUTO_MIN_VAL_ROWS`) and never warns; `patience=None` restores the old behaviour.
- `patience` now always has data to monitor: without `val_data=`, models hold out `val_split` (default 0.1, stratified for
  classification) of the training rows; `val_split=0` disables it and `patience` warns. New attributes `n_val_`, `best_epoch_`,
  `stopped_epoch_`. `partial_fit` never holds rows out. Early stopping is still off by default.
- `sc.warmup()` pays PyTorch's one-time optimizer start-up cost; `sc.benchmark` calls it so the first model's timing is fair.
- docs/TUNING.md and scripts/tune_defaults.py, scripts/tune_followup.py: measured evidence for the training defaults. No default
  learning rate or epoch count was changed.
- `sc.benchmark(models, X, y, groups=None, seeds=5, baselines=True)`: fair model comparison with group-disjoint splits, mean ± std
  over seeds, automatic majority and scaled scikit-learn baselines, and a printed table. Returns a `BenchmarkResult`.
- New optional extra `bench` (scikit-learn); `dev` now includes it.
- Text input: `TextVectorizer` (TF-IDF, optional SVD), `TokenEncoder` (padded token ids) and `TextModel`, which puts any
  registry model behind raw-text `fit` / `predict` / `evaluate` / `save` / `load`. Encoders are fitted on training text only
  and saved as JSON.
- The README model table is generated from the registry (`python scripts/update_readme.py`); a test fails if it drifts.
- Every registered class now has its own docstring (38 were missing); a test enforces it.
- `sc.available()` no longer lists `unit_tests` (not a model). `register(..., hidden=True)` and
  `available(include_hidden=True)` keep such helpers creatable by name.

## 0.7.0
- Automatic data preparation: `load_dataset`, `Dataset.report/prepare/prepare_sequences/prepare_images`, a saved-and-reloadable
  `Pipeline`, `auto_model`, `check_arrays`. Handles messy CSVs (formats, missing values, categories, dates), splits without leakage.
- Models now raise a clear error for text or NaN input instead of failing obscurely.

## 0.6.0
- Added `CNN`, a compact ResNet-style convolutional network for images (classification and regression).
- Added `SpikingNetwork`, a leaky integrate-and-fire network trained with surrogate gradients (direct or rate encoding).
- Added `SelfOrganizingMap`, with quantization / topographic error, U-matrix, hit map and unit labelling.
- Removed the experimental C-language helpers; program tools are Python-only.
- Packaging: full project metadata, `slow` test marker, CI and publish workflows.

## 0.5.0
- Search (genetic algorithm, successive halving, simulated annealing), program synthesis and Datalog,
  retrieval and case memory, learning strategies, verification and property testing, code generation,
  experiment design and statistics, and classical ML (random forest, k-means, naive Bayes).

## 0.4.0
- Sequence, attention, memory, metric / few-shot, graph, tree and pointer models; deep RL; meta-learning;
  more learning rules and optimizers.

## 0.1.0 - 0.3.0
- Vector/tabular networks, optimizers, unsupervised models, Hebbian rules, continual learning, tabular RL.
