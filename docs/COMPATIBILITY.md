# Compatibility matrix

What has actually been run, by whom, and what has not. "Tested" means a test suite or the tutorials ran and passed; it does not
mean every model was exercised on that platform.

| Environment | Fast tests | Slow tests | Tutorials | Sentinel | Status |
|---|---|---|---|---|---|
| Linux, Python 3.12, CPU (maintainers' sandbox) | passed | passed | passed | passed | tested by the maintainers |
| Ubuntu, Python 3.11, 3.12, 3.13, 3.14, CPU (GitHub Actions) | run on every push | weekly, Python 3.12 only | not run in CI yet | not run in CI yet | CI job exists (`ci.yml`) |
| Windows | - | - | - | - | **not run yet.** An `import` failure was found by a reviewer and fixed (see below); no Windows run exists |
| macOS | - | - | - | - | **not tested** |
| NVIDIA GPU (CUDA) | - | - | - | - | **not tested**; models move to the GPU automatically when PyTorch sees one |

## What was found and fixed for Windows

A reviewer pointed out that `import saturncube` would fail on Windows: the code sandbox imported the POSIX-only `resource` module at module
level. That was confirmed in the code and fixed: the import is optional, the sandbox enforces only its wall-clock limit where the CPU, memory
and file-size limits cannot be applied (with a warning, and `strict=True` to refuse), processes are killed with `taskkill /T` instead of a
process group, the child process gets the minimal environment Python needs on Windows, and source files are written as UTF-8.

How this was checked, and its limits: the tests in `tests/test_platform_compat.py` **emulate** a platform without those POSIX features on
Linux (they block the `resource` module and remove `os.killpg`) and a narrow default text encoding. They are not a run on Windows. Sentinel
also has a permanent static check (`portable: true` in `sentinel.json`) that fails on an unguarded import of a POSIX-only module.

## Optional jobs

`platforms.yml` is an experimental workflow that runs the import check, Sentinel and the fast tests on Windows and macOS. It is allowed to
fail and has not been run yet, so it is not evidence of compatibility until someone reads its results.

## Reporting a result

If you run SaturnCube on a platform that is not marked tested, please open an issue with the result of
`python -m pytest -m "not slow" -q` and the output of `python -c "import torch, saturncube as sc; print(torch.__version__, sc.__version__)"`.
