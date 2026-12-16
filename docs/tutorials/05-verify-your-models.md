# Tutorial 5: Verify your models with Sentinel

**Time:** about 1 minute. **You need:** SaturnCube installed (it includes the `saturncube-sentinel` command).

Sentinel runs your model through a set of simulations and reports what it observed. It does not read your code and judge
it: it runs it. It is **not a sandbox** (do not point it at code you do not trust) and it does not tell you whether a model
learns well, only whether it behaves sensibly. Run these commands in an empty folder.

## 1. Check models that ship with SaturnCube

```bash
saturncube-sentinel simulate --model gru --model mlp
```

```text output
simulating 2 models
  gru                        covered
  mlp                        covered

# Sentinel verification report

**Verdict: PASSED** (nothing failed in the stages you asked for: simulation. This is not a full verification)

- repository: `/path/to/project`
- created: 2026-12-15T13:02:34+00:00, Sentinel 0.2.0
- environment: Python 3.12.3, Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39, library 0.8.0

## Simulation

2 models simulated, 0 not simulated.

## What was NOT verified

- static checks did not run
- the test suite did not run
- only the Python and platform in 'environment' were tried (other Python versions, GPU and other operating systems were not)
- scenarios use tiny synthetic data: they show that a model runs and behaves sensibly, not that it learns well

report: ./.sentinel/report-20261215T130234.md
```

Each model is fitted on tiny synthetic data in a separate process and put through ten scenarios, such as "same seed gives the
same result", "predicting twice gives the same answer", "a saved and reloaded model predicts the same" and "empty or NaN
input raises a clear error". The command exits with code 0 when nothing failed (`PASSED`: you only asked for the simulation
stage). `VERIFIED` is reserved for `saturncube-sentinel check`, which also runs static checks and the test suite.

## 2. Check a model of your own

Save this as `my_models.py`. It is a linear model with a bug: its output scale changes every time it is called.

```python file=my_models.py
import torch.nn as nn
from saturncube.base import BaseModel, register


class _Net(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.lin(x) * (1 + 0.01 * self.calls)     # BUG: the output scale drifts with every call


@register("drifting_linear", family="vector")
class DriftingLinear(BaseModel):
    """A linear model with a hidden-state bug."""
    def build(self, d_in, d_out):
        return _Net(d_in, d_out)
```

`--plugin` imports your module so that Sentinel can find the model it registers:

```bash exit=1
saturncube-sentinel inspect drifting_linear --plugin my_models
```

```text output
simulating 1 models
  drifting_linear            covered

# Sentinel verification report

**Verdict: FAILED** (simulation)

- repository: `/path/to/project`
- created: 2026-12-15T13:02:45+00:00, Sentinel 0.2.0
- environment: Python 3.12.3, Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39, library 0.8.0

## Simulation

1 models simulated, 0 not simulated.

| model | scenario | status | detail |
|---|---|---|---|
| drifting_linear | batch_invariance | warn | predicting one row alone differs from predicting it inside a batch by 0.00631 (legitimate only for models that use the whole batch) |
| drifting_linear | repeated_predict | fail | predicting twice on the same fitted model gives different results (hidden state changes during predict) |
| drifting_linear | save_load | fail | a loaded model predicts differently (max difference 0.00652) |

## Diagnosis (rule-based classification, not a verified cause)

- `simulate drifting_linear/repeated_predict`: **hidden_state**. The model's output changes between identical calls: something inside it keeps state that predict should not change (a counter, a cache, a random draw that is not seeded).
- `simulate drifting_linear/save_load`: **state_not_saved**. Saving and loading changed the predictions: some state is not saved (a tensor that is not a parameter or buffer, or an attribute that is rebuilt differently on load).

## What was NOT verified

- static checks did not run
- the test suite did not run
- 1 simulation warning was not treated as a failure
- only the Python and platform in 'environment' were tried (other Python versions, GPU and other operating systems were not)
- scenarios use tiny synthetic data: they show that a model runs and behaves sensibly, not that it learns well

report: ./.sentinel/report-20261215T130245.md
```

Sentinel reports `FAILED` (exit code 1) and names the scenarios that failed. Each failure is run a second time on its own; the
JSON report records whether it `reproduced`, and only reproduced failures get regression tests (step 3). A `warn` is something worth a look that is not necessarily a bug: for
instance, predicting one row alone should match predicting it inside a batch, unless your model uses the whole batch.

## 3. Read the diagnosis, then pin the bug with a test

```bash
saturncube-sentinel investigate
```

```text output
latest report: 2026-12-15T13:02:45+00:00, verdict FAILED

simulate drifting_linear/repeated_predict
  category: hidden_state
  hint: The model's output changes between identical calls: something inside it keeps state that predict should not change (a counter, a cache, a random draw that is not seeded).
  evidence: predicting twice on the same fitted model gives different results (hidden state changes during predict)

simulate drifting_linear/save_load
  category: state_not_saved
  hint: Saving and loading changed the predictions: some state is not saved (a tensor that is not a parameter or buffer, or an attribute that is rebuilt differently on load).
  evidence: a loaded model predicts differently (max difference 0.00652)
```

The diagnosis is a rule-based classification of the failure text. It is a hint, not a verified cause. To keep the bug from
coming back, ask Sentinel to write a regression test for the failures that reproduced:

```bash
saturncube-sentinel regress
```

```text output
wrote 2 regression tests
  ./tests/regressions/test_sentinel_drifting_linear_repeated_predict.py
  ./tests/regressions/test_sentinel_drifting_linear_save_load.py
```

That writes a pytest file that calls the failing scenario again and fails until the bug is fixed.

## 4. Fix the bug and check again

Remove the drift in `my_models.py`:

```python file=my_models.py
import torch.nn as nn
from saturncube.base import BaseModel, register


class _Net(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.lin(x)


@register("drifting_linear", family="vector")
class DriftingLinear(BaseModel):
    """A linear model, now without the bug."""
    def build(self, d_in, d_out):
        return _Net(d_in, d_out)
```

```bash
saturncube-sentinel inspect drifting_linear --plugin my_models
```

```text output
simulating 1 models
  drifting_linear            covered

# Sentinel verification report

**Verdict: PASSED** (nothing failed in the stages you asked for: simulation. This is not a full verification)

- repository: `/path/to/project`
- created: 2026-12-15T13:02:50+00:00, Sentinel 0.2.0
- environment: Python 3.12.3, Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39, library 0.8.0

## Simulation

1 models simulated, 0 not simulated.

## What was NOT verified

- static checks did not run
- the test suite did not run
- only the Python and platform in 'environment' were tried (other Python versions, GPU and other operating systems were not)
- scenarios use tiny synthetic data: they show that a model runs and behaves sensibly, not that it learns well

report: ./.sentinel/report-20261215T130250.md
```

## What Sentinel does not do

- It simulates the vector, sequence and vision model families so far; the report lists every model it did not simulate and
  why. See [Sentinel](../SENTINEL.md).
- It runs your code with your permissions. For code you do not trust, use a container or a virtual machine.
- A model passing every scenario does not mean the model is good, only that it behaves sensibly on tiny synthetic data.

## Where to go next

Return to the [documentation home](../index.md), or open the [model catalog](../MODEL_CATALOG.md) to see everything you can
build.
