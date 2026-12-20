# Contributing to SaturnCube

Thank you for considering a contribution. SaturnCube is an alpha project, and the most valuable help right now is simple:
install it, try to build something, and tell us where you got stuck.

## Easy ways to help

- **Report a problem.** An unclear error message or a confusing page is a real bug. Open an issue and include your Python
  version, PyTorch version, operating system, and the full error message.
- **Try it on a platform we have not tested.** Windows, macOS and GPUs are marked untested in the
  [compatibility matrix](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/docs/COMPATIBILITY.md). A report of what worked and what did not is a contribution.
- **Improve the docs.** If a tutorial step did not work or was unclear, fix the page. The code in the tutorials is run by the
  tests, so a wrong example fails the build.
- **Add a model, a tutorial, or a benchmark.** See below.

## Set up

```bash
git clone https://github.com/ChristopherDarien-3/SaturnCube.git
cd SaturnCube
pip install torch --index-url https://download.pytorch.org/whl/cpu    # skip if you already have PyTorch
pip install -e ".[dev]"
```

Run the tests:

```bash
pytest -m "not slow"        # the fast suite: about three minutes on one CPU core
pytest -m slow              # the slow suite: several more minutes
```

Check the repository the way a maintainer would, with Sentinel (static checks, the fast tests and simulations):

```bash
python -m saturncube_sentinel check --tier quick
```

## What a good change looks like

1. **A test that would fail if the change were wrong.** A good habit: after writing the test, break your change on purpose
   (flip a condition, drop a line) and confirm that a test fails. A test that still passes does not check anything.
2. **A docstring on every registered class.** The first sentence appears in the model catalog, and a test enforces that each
   registered class has its own.
3. **Regenerate the catalog** after adding or changing a registered class: `python scripts/update_catalog.py`.
4. **Documentation code is executed.** If you change a tutorial, run `python scripts/fill_outputs.py docs/tutorials/NAME.md`.
   It runs every code block and rewrites the printed output from the real run, so the page cannot drift from the code.
   If you change the source, regenerate the HTML code maps: `python scripts/make_diagrams.py`
   (`tests/test_diagrams.py` fails while they are stale).
5. **A line in `CHANGELOG.md`.**
6. **No claim without a measurement, and limits stated plainly.** If a model or option did not help in your experiment, say
   so in the docs; the project keeps its negative results.

## Adding a model

Register it with its own docstring and a family:

```python
from saturncube.base import BaseModel, register

@register("my_model", family="vector")
class MyModel(BaseModel):
    """One sentence describing the model. It appears in the catalog."""
    def build(self, d_in, d_out):
        ...   # return a torch.nn.Module
```

In your pull request, show how it compares with a baseline using `sc.benchmark` (several seeds, paired difference), and
include the numbers even if the model does not win. Run `python -m saturncube_sentinel inspect my_model --plugin your_module`
to check that it behaves sensibly (same seed gives the same result, save and load round-trips, clear errors on empty or NaN
input).

## Building the documentation site

```bash
pip install -e ".[docs]"
mkdocs serve        # live preview at http://127.0.0.1:8000
mkdocs build --strict
```

## Reporting a security problem

Please read [SECURITY.md](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/SECURITY.md) first. In short: `load()` unpickles files, and Sentinel runs the code it checks.

## Questions

Open an issue. There is no chat room or forum yet.
