# Sentinel: verification from the outside

Sentinel (`saturncube_sentinel`, command `saturncube-sentinel`) checks a repository by **executing it and collecting
evidence**. It never decides that something works because it reads well. It is a separate package that does not import
SaturnCube in its own process: the test suite runs in a subprocess and the simulations run in worker processes, so a
broken library is a finding in the report, not a crash of the checker. It uses only the standard library.

```
saturncube-sentinel check                      # static checks + quick tests + simulations, writes .sentinel/report-*.md and latest.json
saturncube-sentinel check --tier full          # include the tests marked slow
saturncube-sentinel simulate --family sequence # only the simulations
saturncube-sentinel inspect gru                # one model; or a directory path for static checks only
saturncube-sentinel inspect mymodel --plugin my_pkg.my_module   # a contributed architecture, imported in the worker
saturncube-sentinel investigate                # classify the failures of the latest report
saturncube-sentinel regress                    # write regression tests for failures that reproduced
```

Exit code 0 = `VERIFIED` (static checks, tests and simulation all ran and passed) or `PASSED` (the stages you asked for passed; a run of
only `simulate` or `inspect` is `PASSED`, never `VERIFIED`), 1 = `FAILED`, 2 = `INCOMPLETE` (a stage you asked for did not run). `sentinel.json` in the repository root holds
constructor arguments for models that need them (`model_args`) and file globs that must not exist (`forbid`).

## What it checks

- **Static** (standard library only): every `.py` file compiles; **portability**: an unguarded module-level import of a POSIX-only module
  (`resource`, `fcntl`, ...) is a failure when `sentinel.json` sets `"portable": true`, and a use of an attribute such as `os.killpg` that the
  file does not test for with `hasattr` is a warning; imports of the library's own packages that are not
  declared in `pyproject.toml` (a module-level import of something undeclared, or of an optional extra, fails; a lazy
  import of something undeclared warns; an import guarded by `try/except ImportError` is ignored); `__version__` against
  the newest numbered `CHANGELOG.md` heading and the README status line; files matching a forbidden glob.
- **Tests**: the repository's own pytest suite in a subprocess (tier `quick` = `-m "not slow"`, `full`, or `none`), read
  from the JUnit XML it writes, with a time limit. A run that collects no tests is a failure.
- **Simulation**: for every registered `BaseModel` of the vector, sequence and vision families, on tiny synthetic data:
  `fit_predict` (shapes, finite probabilities that sum to 1), `determinism` (same seed, same result), `batch_invariance`,
  `gradients` (finite, reaching the parameters; skipped for models that do not learn by backpropagation), `training_diagnostics` (the recorded
  training loss is finite and `training_report()` is `ok`),
  `extreme_inputs`, `repeated_predict` (no hidden state), `save_load` (the loaded copy predicts the same),
  `empty_input` and `nan_input` (a clear `ValueError`). A model that hangs is killed after `--stall` seconds without
  progress and the run continues after it; a worker that dies is recorded with its exit code. Every failing scenario is
  re-run alone in a fresh worker (`reproduced`).
- **Diagnosis**: rule-based classification of failure texts (shape mismatch, non-finite values, missing dependency,
  serialization, ...). It classifies; it does not claim to know the cause. `--explain-with package.module:function` plugs
  in an external explainer (an AI model, for example); its output is shown as an **unverified suggestion** and never used as
  evidence. No explainer is shipped and Sentinel makes no network calls.
- **Regression tests**: `regress` writes `tests/regressions/test_sentinel_<model>_<scenario>.py` for each failure that
  reproduced; it fails until the bug is fixed.

The report always ends with **what was not verified**: stages that did not run, slow tests skipped by the tier, registry
entries without a generic scenario (with the reason per model), warnings that were not treated as failures, and the limits of
a single Python and platform and of tiny synthetic data.

## What it is not

- **Not a sandbox.** Child processes get a scrubbed environment (variables that look like secrets are removed), time
  limits and an optional memory limit on Linux, but they run as you, with network access. Run untrusted contributions in a
  container or a virtual machine.
- **Not an AI agent.** Of the staged plan (0.1 orchestration and reports, 0.2 simulation, 0.3 AI diagnosis, 0.4 AI-generated
  test cases, 0.5 controlled fix suggestions, 1.0 CI integration), this version covers 0.1 and 0.2, a rule-based part of
  0.3 with the explainer hook, and regression-test generation from reproducible failures. There is no AI test generation, no
  automatic fixing, and no CI workflow for it yet.
- **Not complete coverage.** The generic scenarios apply to 56 of the 144 registry entries (the vector, sequence and vision
  families). The other 88 are listed as not simulated, with reasons: graph, memory, metric, unsupervised and bio families
  need their own input profiles; agents, tools and wrappers are not `BaseModel`s; two sequence models need special
  constructor arguments.
- The scenarios show that a model runs and behaves sensibly. They do not show that it learns well.

## What its first run found

On SaturnCube 0.8.0 (see CHANGELOG): fitting on an empty array raised a bare `ZeroDivisionError` in every family tested, and
the sequence models accepted NaN inputs silently while vector models refused them. Both were fixed in the library, with tests.
Two failures it first reported (contrastive_hebbian and equilibrium_propagation on the gradient scenario) were mistakes of
the scenario, not of the library: those models learn with their own rule and have no backpropagation graph. The scenario now
skips such models and says why. The final run: 56 models simulated, no failures, no warnings.
