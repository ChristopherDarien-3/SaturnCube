# Training diagnostics

When a model trains badly, the first question is *what happened during training*. Every SaturnCube model that trains by
ordinary backpropagation records its losses and gradient norms, stops with a clear error if the loss turns into NaN or
infinity, and can clip gradients if you ask it to.

## The training report

```python
import numpy as np
import saturncube as sc

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 8)).astype("float32")
y = (X[:, 0] + X[:, 1] > 0).astype("int64")

model = sc.MLP(seed=0, epochs=10).fit(X, y)
print(model.training_report())
```

```text output
Training report
---------------
Status:           ok
Epochs run:       10
Training loss:    first 0.6301, last 0.02428, lowest 0.02428
Gradient norm:    typical 0.2331, largest 0.6223, last epoch 0.1487 (50 steps)
```

`training_report()` returns a `TrainingReport`: print it, index it (`report["loss_last"]`) or turn it into a dictionary with
`.to_dict()`. The gradient norm is the size of the whole gradient before any clipping, measured after every backward pass.
"Observations" are descriptions with stated thresholds: a gradient norm more than 100 times the typical one, or an epoch whose
loss is more than 10 times the best earlier epoch. They tell you where to look; they do not say why it happened.

Models that learn with their own rule instead of backpropagation (for example `dfa` or the Hebbian models) have no gradient
norms and say so. Their losses are still recorded.

## A diverging run stops with a message

If a batch loss becomes NaN or infinite, training stops at once instead of continuing with ruined weights:

```python
bad = np.random.default_rng(0).normal(size=(64, 4)).astype("float32")
target = (bad[:, 0] * 1000).astype("float32")
try:
    sc.MLP(seed=0, epochs=30, lr=1e8, optimizer="sgd", normalize=False).fit(bad, target)
except sc.TrainingDivergedError as e:
    print(e)
```

```text output
training diverged: the loss became infinite at epoch 2, step 1 (the last finite batch loss was 8.751e+05). Things to try: a smaller learning rate (for example lr=1e-4), gradient clipping (clip_grad_norm=1.0), checking the inputs for extreme values, and for a stacked architecture fewer or shallower blocks. model.training_report() shows the gradient norms recorded before this point.
```

The error names the epoch and step, and the report still describes the run up to that point. Inside `sc.benchmark`, a model that
diverges is shown as a failed run with this message and the other models carry on.

## Gradient clipping

`clip_grad_norm=1.0` rescales any gradient whose norm exceeds 1.0 down to 1.0, before the optimiser step. It is off by default, so
default training is exactly as before. The report shows how many steps were clipped. Here the threshold is set just above the
typical gradient norm of the run above (0.23), so that some steps are clipped:

```python
clipped = sc.MLP(seed=0, epochs=10, clip_grad_norm=0.3).fit(X, y)
print(clipped.training_report())
```

```text output
Training report
---------------
Status:           ok
Epochs run:       10
Training loss:    first 0.6302, last 0.02118, lowest 0.02118
Gradient norm:    typical 0.2319, largest 0.6227, last epoch 0.1427 (50 steps)
Clipping:         at norm 0.3; 20 of 50 steps were clipped
```

Two things to know:

- **Clipping works much better with SGD than with Adam.** Adam rescales gradients itself, so shrinking every gradient by the same
  factor changes its updates little. In our test (one epoch, one batch), a tiny clip made SGD move the weights about a thousand
  times less, while Adam with the same clip still moved them about a third as far. Clipping helps most when a few steps have
  spikes much larger than the rest.
- **Clipping is not always better.** See the experiment below.

## What it costs

Measuring the gradient norm takes extra time on every step. In our measurements (best of five, one CPU core) it added about 4% to
a ResNet, 10% to a GRU, 12% to a small transformer and 23% to a tiny MLP, where each step is very cheap. Pass
`track_gradients=False` to turn the measurement off and get the previous speed (clipping, if you ask for it, still measures).

## An experiment: do stacked blocks blow up?

A reviewer reported that stacking several deep blocks made the loss "extremely high" at the default learning rate. We tried to
reproduce that with `benchmarks/stack_depth.py`: a pattern hidden in noise, hidden size 64, default learning rate, one seed,
with and without `clip_grad_norm=1.0`.

| Stack (blocks) | Setup | Clip | Test loss | Test accuracy | Largest gradient norm | Status |
|---|---|---|---|---|---|---|
| `sparse_attention` (1) | 600 x 64 steps, 30 epochs | none | 0.092 | 0.980 | 9.9 | ok |
| `sparse_attention` (1) | same | 1.0 | 0.081 | 0.980 | 4.7 | ok |
| `sparse_attention`, `mamba`, `sparse_attention` (3) | same | none | 0.066 | 0.973 | 13 | ok |
| `sparse_attention`, `mamba`, `sparse_attention` (3) | same | 1.0 | 0.049 | 0.980 | 11 | ok |
| `transformer_encoder` x 8 | 400 x 32 steps, 20 epochs | none | 0.420 | 0.840 | 7.7 | ok |
| `transformer_encoder` x 8 | same | 1.0 | 0.182 | 0.930 | 11.2 | ok |
| `transformer_encoder` x 12 | same | none | 0.774 | 0.580 | 5.6 | ok |
| `transformer_encoder` x 12 | same | 1.0 | 0.694 | 0.500 | 5.6 | ok |
| (`sparse_attention`, `mamba`) x 3 (6) | same | none | 0.126 | 0.970 | 9.1 | ok, one loss jump |
| (`sparse_attention`, `mamba`) x 3 (6) | same | 1.0 | 0.180 | 0.950 | 10.2 | ok, one loss jump |

What this does and does not show (one seed per row, small synthetic data, so differences of a few points are not reliable):

- **We could not reproduce a blow-up.** No run produced NaN, and the largest gradient norm was about 13. The shallow and mixed
  stacks trained fine at the default learning rate.
- **Very deep stacks trained poorly without exploding.** Twelve transformer blocks stayed near chance for 20 epochs, with moderate
  gradient norms and a loss near 0.7. That looks like difficult optimisation, not exploding gradients. A high log-loss by itself
  does not tell you which: look at the report.
- **Clipping helped one deep stack a lot (accuracy 0.84 to 0.93), did nothing for another, and slightly hurt the 6-block mix.**
  So we do not apply it by default, and we did not add a rule that lowers the learning rate for stacks: nothing here supports one.
- The report did catch real loss jumps in runs that ended up fine (for example the single `sparse_attention` block, whose loss rose
  from 0.007 to 0.164 at epoch 23 before recovering). Unstable episodes happen even in a single block at default settings.

## What is not done

Architecture-specific recipes (tested learning rates and clipping per architecture) and automatic learning-rate rules are not
built. They would need experiments across more seeds, tasks and depths than the one above.
