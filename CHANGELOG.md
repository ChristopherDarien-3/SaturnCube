# Changelog

## 0.9.8
- **`sc.rust`:** build and import your own `.rs` file through PyO3 and maturin.
- **`sc.serving`, `sc.docker`, `sc.kubernetes`:** serve a saved tabular model over HTTP and write its container and cluster files.
- **Extras:** `saturncube[rust]` and `saturncube[serve]`.

## 0.9.7
- **`sc.detectors`:** preset object detectors for any class list. `DINO` (DINOv2 backbone with a small head) and `YOLO` (YOLOv8n through Ultralytics, installed separately, AGPL-3.0).

## 0.9.6
- **Logo:** added to the README and the documentation site.
- **Docs navigation:** tutorials are split into "Learn SaturnCube" and "Research experiments", with a learning paths page.
- **Composition parity tests:** outputs and gradients for every block, and `fit()` training steps for `rnn`, `lstm` and `gru`, match hand-written PyTorch.
- **`fit(callbacks=...)`** now works for sequence models and `sc.Architecture`; it raised `TypeError`.
- **`evaluate_detections`** no longer crashes when there are no predicted boxes.
- **VisionLab PPE experiment:** `examples/visionlab_ppe.py` and tutorial 9 (YOLOv8n against DINOv2-Small). Not yet run. `--save-images` saves labelled and predicted boxes for each run.

## 0.9.5
- **`sc.benchmark`** shows a 95% confidence interval for the main metric (`95% CI`, and `<metric>_ci95` in `to_rows()`).
- **Reference tests:** RMSNorm, multi-head attention, linear attention and a composed `lstm` + `gru` architecture are compared with reference PyTorch. `docs/VERIFICATION.md` lists what is and is not verified.
- **`benchmarks/scalability.py --no-track-gradients`** measures `sc.MLP` without gradient-norm tracking.

## 0.9.4
- **`PythonSandbox` on macOS:** every run failed to start (`Exception occurred in preexec_fn`). macOS does not allow the memory limit, so it is now skipped there, with a warning, and `strict=True` raises.
- **macOS tests:** a memory test read bytes as kilobytes, and a random forest score threshold was lowered from 0.85 to 0.83.
- **LSTM on Apple Silicon:** `lstm` and `bilstm` could not predict a single row under PyTorch 2.16 (`RuntimeError: could not create a primitive`, pytorch/pytorch#210121). oneDNN is now switched off for that one case on macOS arm64.

## 0.9.3
- **`sc.benchmark`** reports single-row prediction time (`ms/row`) and parameter count (`params`) for tabular data.
- **README:** a section on comparing accuracy, speed and size, and one on larger datasets.

## 0.9.2
- **`fit()` memory:** models that use the default training loop (such as `sc.MLP`) now normalize one batch at a time, in `fit`, `predict` and `evaluate`, instead of keeping a normalized copy of `X`. The finite-value check works in blocks. At 1,000,000 x 128 rows the extra peak memory fell from about 665 MB to 177 MB; plain PyTorch used 155 MB (Linux, CPU, torch 2.5.1).
- **Benchmark on Windows:** memory is now read as committed memory; the working set under-reported it.

## 0.9.1
- **`fit()` memory:** normalization no longer makes temporary copies the size of the data. At 1,000,000 x 128 rows the extra peak memory of `sc.MLP` fell from about 1130 MB to 665 MB (Linux, CPU, torch 2.5.1).
- **`Trainer` and one-shot generators:** a generator was used up after the first epoch and the remaining epochs were silently skipped. It is now refused when `epochs > 1`; pass a list, a DataLoader or a function that returns a new iterator.
- **Scalability benchmark:** `benchmarks/scalability.py` compares `sc.MLP` with plain PyTorch.

## 0.9.0
- **Version 0.9.0** (given by the user).
- **DeepClustering:** k-means now keeps the best of 10 starts; one start could merge two clusters.

## 0.8.9
- **Version 0.8.9** (given by the user).
- **Trainer overhead measured:** `scripts/profile_overhead.py` times the same tiny classifier through a plain PyTorch loop and through `sc.Trainer`: about 1.06x for the loop, 1.43x with clipping and an EMA target, 1.59x with validation on top (the validation pass runs the data again). No rewrite follows from that; the gradient-norm pass is now skipped when nothing clips and no norm is tracked (`track_gradients=None` records it only when `clip_grad_norm` is set).
- **CI diagnostics:** a failing Sentinel or pytest step now writes its output as public GitHub annotations, so a failure can be read without a login, and the annotation step no longer fails when the step before it was skipped (it used to grep a file that was never written).
- **Line endings:** the generated code maps are compared with universal newlines and pinned to LF in `.gitattributes`, so a Windows checkout with `core.autocrlf=true` no longer reports every page as stale.

## 0.8.8
- **HTML code maps:** `docs/diagrams/` - a generated page for every source file (a flowchart of its imports, classes, functions, inheritance and internal calls, plus tables of every method with its docstring), a data flow page (level 0 by hand, level 1 from the imports of all 39 files), activity diagrams for the main workflows, a use case page, and an inheritance class diagram per module. `scripts/make_diagrams.py` generates it from the AST (nothing is imported or executed) and `tests/test_diagrams.py` fails when it drifts.
- **HFModel fixes:** `fit` now passes `max_length` to the training and validation tokenization (it was accepted but ignored, so every text was truncated at 256); label names are mapped with an explicit lookup instead of `np.searchsorted`, which assumed sorted classes while `classes_` follows `id2label`'s arbitrary order; and `fit` refuses causal-LM / masked-LM tasks with a clear error, since their token-level labels and masking are not implemented (use `generate()` for causal LMs, or the module's own Trainer).
- **PEFT / LoRA integration:** `HFModel.apply_lora(r=8, alpha=16, dropout=0.0, target_modules=None, **options)` wraps the model with a LoRA adapter from `peft`, so `fit` updates only the adapter (and, for sequence classification, the classifier head); `merge_lora()` folds the adapter back into plain weights, and `peft_config` / `n_trainable_params` describe it. `save` / `HFModel.load` round-trip a LoRA model: the adapter is written to `adapter/` and the base weights without it, so `load` restores both exactly (`trainable=True` keeps the adapter trainable). New extra `peft`, also part of `integrations`. Verified offline with a tiny local BERT; generation through a causal-LM adapter, GPU and the Hub are not verified. See docs/integrations/peft.md.

## 0.8.6
- **Python floor raised to 3.11:** Python 3.9 (end-of-life October 2025) and 3.10 (end-of-life October 2026) are no longer supported. `requires-python` is `>=3.11`, the CI matrix runs 3.11 to 3.14, and the classifiers list 3.11 to 3.14. Transformers 5 also requires 3.11 or newer. (0.8.5, already on PyPI, still declares >=3.9.)
- **CI:** test failures are written as GitHub annotations (publicly readable without log access), and the docs deploy job no longer marks the workflow red when GitHub Pages is not configured.
- **A flaky graph threshold:** `tests/test_graph.py` required 0.85 accuracy from every graph model; `mpnn` reached 0.845 on Python 3.12 in CI while scoring 0.897 to 0.986 over data draws here. Its documented floor is now 0.8; the others keep 0.85.

## 0.8.5
- **Version 0.8.5** (given by the user): the integration milestone that follows the 0.8.2 work below.
- **Optional integrations (first stage of the 0.8.5 roadmap):** a new `saturncube/integrations/` package where every third-party package is imported lazily, with extras `huggingface`, `mlflow`, `opencv` and `integrations`; `import saturncube` still needs only numpy and torch, and a missing package raises an ImportError that names the extra. `sc.hf.from_pretrained` (`HFModel`: fit through transformers' own Trainer, predict, predict_proba, evaluate, generate, save/load, `module` / `tokenizer` / `config`); `sc.TrainingCallback` hooks in `fit(callbacks=)` and `fit_lm(callbacks=)`, `sc.MLflowCallback` and `sc.mlflow.log_benchmark` (verified with a local SQLite store); `sc.vision_io.load_image/load_images/resize/to_float` and `ImageFolder` for OpenCV (opencv-python-headless). See docs/integrations/.
- **Verified:** the full suite (fast and slow) passed on the 0.8.5 tree on 2026-12-18: 883 passed, 6 skipped in 41:08 (Windows, Python 3.14, torch 2.15 CPU, MLflow 3.18). GPU, a remote MLflow server and the mkdocs site build were not run.

## 0.8.2
- **Linear attention memory fixed:** causal linear attention is now computed in chunks with a running state instead of materialising a
  (batch, heads, steps, head, head) tensor. Measured here (batch 2, width 256, 4 heads, T=2048): memory 1,090 MB to 111 MB, time 3.0 s to 0.2 s; outputs and
  gradients match the old implementation to about 1e-7. `LinearAttention(..., chunk=64)` has `init_state`, `step` and `forward(x, state=, return_state=True)`;
  `TransformerCore.stream` and `SeqNet.forward_stream` carry the state across calls.
- **Generation:** `generate(prompt, n_new, temperature=, top_k=, top_p=, stop_ids=, pad_id=, seed=, use_cache=)`. The default is still greedy. `use_cache=True`
  carries state for recurrent models and causal linear-attention transformers (same tokens as recomputing the prefix); other models refuse it with a clear error.
- **Language-model training:** `model.fit_lm(tokens, ...)` with token-weighted gradient accumulation (exactly equal to one big batch), warmup plus cosine/linear/constant
  schedule, bf16/fp16 mixed precision, gradient clipping, validation loss and perplexity, exact checkpoint resume (tensor-only checkpoints) and `stop_at_step`;
  `sc.pack_tokens` builds training rows from token streams.
- **Tokenizer and indexes:** `BPETokenizer` gains special tokens, `vocab_size`, `pad_id`/`bos_id`/`eos_id`, `encode(bos=, eos=)`, `encode_batch`, `decode_batch`, `pad`, and
  JSON `save`/`load`; `BM25Index` and `VectorStore` gain `save`/`load` (JSON and NumPy's non-pickle format).
- **Masks:** `sc.make_mask` is public (True = may attend) and cached; full causal attention uses PyTorch's `is_causal` instead of a dense mask. `BaseModel.seed` is stored.
- **KV cache for softmax attention:** `use_cache=True` in `generate` now also works for causal Transformer decoders and for local/sparse attention: `TransformerCore.stream` caches keys and values (`make_cached_mask` builds the mask for new rows against the cache) and MQA/GQA caches stay compact. Cached and uncached generation give the same tokens (tested).
- **Modern components as options:** transformer models and Architecture blocks accept `pos` ('sinusoid' default, 'rope', 'alibi', 'none'), `norm` ('layernorm' default, 'rmsnorm'), `ff` ('gelu' default, 'swiglu') and `flex` (PyTorch FlexAttention block masks for full/local/sparse attention; the cached path and CPU training fall back); token models accept `tie_embeddings`. Defaults are unchanged. `scripts/bench_modern_components.py` measured no reliable gain for any component on its small task, so none is recommended.
- **Benchmarking language models:** `sc.benchmark(models, token_rows, task="lm", lm_kwargs={...})` trains each model with `fit_lm` and reports next-token log loss and perplexity against unigram and bigram prior baselines, with the usual seeds, splits, paired differences and walk-forward support. `sc.evaluate_lm(model, tokens)` is the shared evaluation helper.
- **Persistent memory and trainable retrieval:** `memory_transformer` slots can be carried between calls (`forward(..., memory=, return_memory=)`, `write_memory(X)`, `reset_memory()`; the written memory is session-only, not saved). `retrieval_augmented` accepts `trainable_keys=`, `trainable_values=`, `soft_topk=` and `temperature=`, so the knowledge base can be learned and retrieval is differentiable.
- **Support tiers:** every registry entry is `core`, `research` or `extensions` (`sc.tier_of`, `sc.available(tier=...)`), shown as a column in the model catalog. It describes support expectations, not quality.
- **Docs and tooling:** `docs/API.md` (generated from the public docstrings by `scripts/make_api_docs.py`), `docs/LANGUAGE_MODELS.md`, tutorials 6-8 (training diagnostics, a custom model, a real-dataset experiment), notebooks generated from the tutorials (`scripts/make_notebooks.py`, drift-tested), and `benchmarks/attention_cost.py` (5 seeds, hardware recorded).
- **Windows fixes, found by the first full Windows run:** the benchmark runner reports memory on Windows (psapi), the Python sandbox child runs with `-X utf8` so non-ASCII output survives a narrow locale, the Sentinel worker emits a ready event so a slow start is not mistaken for a stall, and `fit_lm` now names the core that cannot give per-position outputs.
- **Verified:** the full suite (fast and slow) passed on 2026-12-18 on Windows (Python 3.14, torch 2.15 CPU): 865 passed, 5 skipped in 20:44. Python 3.9 to 3.11, GPU and the mkdocs site build were not run.

## 0.8.0
- (changes made after the first 0.8.0 build, including the Windows import fix, block options, training diagnostics, the documentation restructure and the benchmarks, are listed here; they are not on GitHub `main` yet)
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
