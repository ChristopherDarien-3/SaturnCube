# Install

SaturnCube needs Python 3.11 or newer, `numpy` and `torch`. It is on PyPI: `pip install saturncube` installs the latest
release. The source tree is 0.8.8, newer than that release until it is published, so you can also install straight
from GitHub (the commands below were run against the repository's `main` branch).

## 1. Create an environment (recommended)

Linux and macOS:

```bash no-run
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use
Command Prompt and `.venv\Scripts\activate.bat`.

## 2. Install PyTorch first if you do not have a GPU

`pip install torch` from PyPI pulls the large CUDA build on Linux, a download of several gigabytes. If you do not have an
NVIDIA GPU, install the CPU-only build first. This is the command the project's own continuous-integration job uses:

```bash no-run
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For a specific CUDA version, use the selector on [pytorch.org](https://pytorch.org/get-started/locally/) to get the right
command for your system, run it, and then continue with step 3. SaturnCube uses the GPU automatically when PyTorch can see
one, and you can force the CPU with `device="cpu"` (for example `sc.MLP(device="cpu")`).

## 3. Install SaturnCube

From PyPI:

```bash no-run
pip install saturncube
```

Or the newest source from GitHub, without needing `git`:

```bash no-run
pip install "https://github.com/ChristopherDarien-3/SaturnCube/archive/refs/heads/main.zip"
```

Or with `git`:

```bash no-run
pip install "git+https://github.com/ChristopherDarien-3/SaturnCube.git"
```

A PyPI install gives the latest published release; the GitHub installs give the current source. Either way you get
the `saturncube-sentinel` command.

### Pin an exact state

`main` moves. To install one commit or tag, put it after `@` (use the hash from the repository's history page):

```bash no-run
pip install "git+https://github.com/ChristopherDarien-3/SaturnCube.git@<commit>"
```

The archive form works the same way: `pip install "https://github.com/ChristopherDarien-3/SaturnCube/archive/<commit>.zip"`.
A pinned install does not change under you, which matters when you want to reproduce a number later.

## 4. Check that it works

```bash no-run
python -c "import saturncube as sc; print(sc.__version__, len(sc.available()))"
```

You should see a version number and the number of registered entries (144 for 0.8.x). Then try the
[quick start](index.md#quick-start).

## Optional packages

| Package | What it adds | Without it |
|---|---|---|
| `scikit-learn` | the scaled logistic-regression baseline row in `sc.benchmark`; the datasets used in the tutorials | the benchmark runs without that row and says so in a note |
| `pandas` | `BenchmarkResult.to_dataframe()` | that one method raises `ImportError`; everything else works |

Install them with `pip install scikit-learn pandas`.

## Google Colab

Colab already has PyTorch. In a notebook cell:

```text
!pip install -q "git+https://github.com/ChristopherDarien-3/SaturnCube.git"
```

We have not run this on Colab ourselves.

## Installing from a clone, for development

```bash no-run
git clone https://github.com/ChristopherDarien-3/SaturnCube.git
cd SaturnCube
pip install -e ".[dev]"
pytest -m "not slow"
```

## What has been tested

- Linux, Python 3.12, CPU: the full test suite and the tutorials (the maintainers' environment).
- Ubuntu, Python 3.11 to 3.14, CPU: the project's continuous-integration job runs the fast tests on every push.
- Windows, macOS and GPUs: **not tested yet.** See the [compatibility matrix](COMPATIBILITY.md).

If something does not work, see [Troubleshooting](TROUBLESHOOTING.md).
