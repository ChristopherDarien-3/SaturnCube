# Troubleshooting

## `ModuleNotFoundError: No module named 'torch'`

PyTorch is not installed in the environment you are using. Install it (see [Install](INSTALL.md), step 2), then check with
`python -c "import torch; print(torch.__version__)"`. If you installed it but still see the error, you are probably running a
different Python from the one you installed into: compare `which python` (Linux, macOS) or `where python` (Windows) with the
interpreter your editor or notebook uses.

## The installation downloads several gigabytes

On Linux the default `pip install torch` includes the CUDA libraries. Without an NVIDIA GPU, install the CPU-only build first
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`) and then SaturnCube.

## `ModuleNotFoundError: No module named 'resource'` (Windows)

Versions of SaturnCube before this was fixed imported Python's POSIX-only `resource` module when the package loaded, so
`import saturncube` failed on Windows. Update to the current `main`. The code sandbox now degrades honestly on Windows: only the wall-clock
timeout is enforced, a warning says so, and `PythonSandbox(strict=True)` refuses to run instead. If you still see this error on the current
version, please open an issue with the full traceback.

## `ValueError: ... unknown option 'd_state' for block 'mamba'. Did you mean 'state_dim'?`

Each block has its own option names, and they differ between blocks (`layers` for the recurrent blocks, `n_layers` for the others, `state_dim`
for the state-space blocks). Run `sc.describe_block("mamba")` to list a block's options and defaults. The width is not a block option: set it once
with `Architecture(hidden=...)`. The same check applies to `sc.create(...)` and `sc.benchmark`, which name the valid options.

## `TrainingDivergedError: training diverged: the loss became NaN ...`

A batch loss turned NaN or infinite, so training stopped instead of continuing with ruined weights. The message says at which epoch and step.
Try a smaller learning rate (`lr=1e-4`), gradient clipping (`clip_grad_norm=1.0`), and check the inputs for extreme values. `model.training_report()`
shows the gradient norms recorded before the failure. See [Training diagnostics](TRAINING_DIAGNOSTICS.md).

## `ValueError: unknown model 'grru' (did you mean 'gru'?)`

The name you gave is not registered. `sc.available()` lists every name; `sc.available("sequence")` lists one family. Names
are not case sensitive.

## `ValueError: fit() needs at least one training row`

`X` has zero rows, often because a filter or a split removed everything. Print `X.shape` and `y.shape` before `fit`.

## `ValueError: ... NaN or infinite values`

SaturnCube refuses inputs that contain NaN or infinity instead of training on them silently. Find them with
`np.isnan(X).sum()` and `np.isinf(X).sum()`, then fill or drop those rows.

## Results change from run to run

Pass `seed=` to the model (`sc.MLP(seed=0)`) and to `sc.benchmark(..., seeds=...)`. With a seed, two runs on the same CPU with
the same versions give identical predictions (checked by [Tutorial 4](tutorials/04-reproducible-experiments.md) and by
Sentinel's `determinism` scenario). GPU runs and runs with other PyTorch versions can differ in the last digits.

## A model in `sc.benchmark` shows `0/3` and `n/a`

That model failed on every run. The reason is printed under the table, for example
`gru failed on 3/3 runs, e.g. ValueError: readout must be 'last', 'mean' or 'all'`. The other models still ran; fix the
settings of the one that failed.

## Training is slow on a CPU

Reduce `epochs=`, use a smaller `hidden=`, or benchmark with fewer seeds first. `verbose=True` prints training progress.
Image models and attention models cost the most; the `fit s` column of `sc.benchmark` tells you what each model costs.

## Loading a model file that someone else sent you

`load()` reads files with `torch.load(..., weights_only=False)`, which can run arbitrary code stored in the file. Only load
model files you created or trust. See [Security](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/SECURITY.md).

## `ImportError` for `pandas` or `scikit-learn`

They are optional. `scikit-learn` adds a baseline row to `sc.benchmark` and provides the datasets used in the tutorials;
`pandas` is only needed for `BenchmarkResult.to_dataframe()`. Install them with `pip install scikit-learn pandas`.

## Sentinel says `FAILED` or `INCOMPLETE`

`FAILED` means a check found a problem; the report names it. `INCOMPLETE` means a stage you asked for did not run (for
example the test suite was not found). `PASSED` means the stages you asked for found nothing, and `VERIFIED` means static
checks, tests and simulation all ran and passed. See [Tutorial 5](tutorials/05-verify-your-models.md).

## Still stuck?

Open an issue with your Python version, your PyTorch version, the operating system, and the full error message:
<https://github.com/ChristopherDarien-3/SaturnCube/issues>.
