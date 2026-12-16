# Tutorial 3: Build your own architecture

**Time:** about 15 seconds on a CPU. **You need:** SaturnCube, installed as in [Install](../INSTALL.md).

`sc.Architecture` stacks existing sequence blocks (recurrent, convolutional, state-space, attention) into one model, checks the
stack before you train anything, and lets you add your own blocks. It works on sequences of shape `(examples, steps, features)`.

## 1. A sequence task

The label is 1 when a short pattern is hidden somewhere in a window of noise.

```python
import json

import numpy as np
import torch.nn as nn
import saturncube as sc

rng = np.random.default_rng(0)
n, T = 400, 24
X = rng.normal(size=(n, T, 2)).astype("float32")
y = rng.integers(0, 2, n)
pattern = np.array([[1, 0], [2, 1], [3, 2], [2, 3], [1, 2]], dtype="float32")
for i in np.flatnonzero(y == 1):
    p = rng.integers(0, T - 5)
    X[i, p:p + 5] += pattern
```

## 2. See what you can stack, and build a stack

```python
print(sc.available_blocks())
```

```text output
['bigru', 'bilstm', 'birnn', 'cnn1d', 'ctrnn', 'elman', 'grouped_query', 'gru', 'linear_attention', 'local_attention', 'lstm', 'mamba', 'memory_transformer', 'multi_query', 'neural_ssm', 'perceiver', 'plastic_rnn', 'recurrent_attention', 'rnn', 's4', 'sparse_attention', 'ssm_attention_hybrid', 'tcn', 'transformer_decoder', 'transformer_encoder', 'universal_transformer']
```

```python
stack = sc.Architecture(blocks=["tcn", "gru"], hidden=24, readout="mean")
stack.summary()
```

```text output
#  block  params  output (batch, steps, width)  causal
-  -----  ------  ----------------------------  ------
0  tcn    14,256  (B, steps, 24)                yes
1  gru    3,600   (B, steps, 24)                yes

hidden=24, readout='mean', stack causal: yes
embedding and head sizes depend on the data; fit (or prepare) the model to see the total
shapes measured on a dry run with 16 random steps
```

The summary is measured, not declared: SaturnCube ran the stack once on random input to record each block's output shape
and to test whether a block can see later steps (the `causal` column). `readout` says how the sequence is turned into one
prediction: `"mean"` averages over steps. (`"last"` uses the final step, `"all"` predicts every step, and `"max"` is
available for stacks and the convolutional models.)

## 3. Find out what a block accepts

Every block has its own options, and names differ between blocks (the recurrent blocks take `layers`, the others `n_layers`;
the state-space blocks take `state_dim`). `sc.describe_block` lists them with their defaults:

```python
sc.describe_block("mamba")
```

```text output
mamba: Mamba-style selective state-space model
(registered block)

Options (give them as ('mamba', {"option": value})):
  n_layers   int    default 2
  state_dim  int    default 8

Set once on Architecture, not on a block: hidden (the width), readout, vocab_size, validate, adapt and the training options (lr, epochs, batch_size, seed, ...).
```

If you use a name from another library, SaturnCube says what it accepts instead of failing deep inside a base class:

```python
try:
    sc.Architecture(blocks=[("mamba", {"d_state": 16})])
except ValueError as e:
    print(e)
```

```text output
blocks[0]: unknown option 'd_state' for block 'mamba'. Did you mean 'state_dim'? Valid options: n_layers, state_dim. See sc.describe_block('mamba').
```

## 4. Mistakes are caught before training

A bidirectional block looks at the whole sequence, so it cannot be used to predict the next token. You find out at once:

```python
try:
    sc.Architecture(blocks=["tcn", "bigru"], hidden=24, vocab_size=10).fit(rng.integers(0, 10, (20, 12)))
except ValueError as e:
    print("refused:", e)
```

```text output
refused: next-token prediction needs a causal stack (step t must not see later steps), but bigru is not causal. Use causal blocks (rnn, lstm, gru, mamba, s4, tcn, transformer_decoder, ...), or set causal=True on attention blocks
```

## 5. Add your own block

A block is a function that takes the hidden size and returns a PyTorch module mapping `(batch, steps, hidden)` to
`(batch, steps, width)`. Registering it by name lets you use it in stacks and keeps saved models loadable by name.

```python
@sc.register_block("gated_linear", replace=True)     # replace=True lets you re-run this cell
def gated_linear(hidden, scale=1.0):
    class Gated(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)

        def forward(self, x):                        # (batch, steps, hidden) -> (batch, steps, hidden)
            return scale * self.a(x) * self.b(x).sigmoid()
    return Gated()


custom = sc.Architecture(blocks=["gru", ("gated_linear", {"scale": 2.0})], hidden=24, readout="mean")
custom.summary()
```

```text output
#  block                    params  output (batch, steps, width)  causal
-  -----------------------  ------  ----------------------------  ------
0  gru                      3,600   (B, steps, 24)                yes
1  gated_linear(scale=2.0)  1,200   (B, steps, 24)                yes

hidden=24, readout='mean', stack causal: yes
embedding and head sizes depend on the data; fit (or prepare) the model to see the total
shapes measured on a dry run with 16 random steps
```

## 6. Write the architecture down

```python
config = stack.to_config()
print(json.dumps(config))
rebuilt = sc.Architecture.from_config(json.loads(json.dumps(config)))
print(rebuilt.to_config() == config)
```

```text output
{"format": "saturncube.architecture/1", "blocks": ["tcn", "gru"], "hidden": 24, "readout": "mean", "vocab_size": null, "validate": true, "adapt": true}
True
```

A config is plain JSON (no weights), so you can keep it next to your results and rebuild the same architecture later.

## 7. Compare your stacks with their own parts

```python
res = sc.benchmark(
    {"gru": ("gru", {"hidden": 24, "readout": "mean"}),
     "tcn + gru": ("architecture", {"blocks": ["tcn", "gru"], "hidden": 24, "readout": "mean"}),
     "gru + gated_linear": ("architecture", {"blocks": ["gru", ("gated_linear", {"scale": 2.0})],
                                             "hidden": 24, "readout": "mean"})},
    X, y, seeds=3, epochs=25)
```

```text output
SaturnCube benchmark: classification, 400 rows, 3 seeds
split: random rows, NOT grouped (train 240 / val 60 / test 100 rows). If rows share a source (patches of one image, repeated measurements) pass groups= or scores may be inflated; for time series use split='walk_forward'.
largest class = 54.2% of all rows

model                                       accuracy  balanced_accuracy           log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  -----------------  ----------------  -----  ---
gru + gated_linear                     0.983 ± 0.006      0.984 ± 0.006  0.05352 ± 0.03039    +0.157 ± 0.042   0.69  3/3
tcn + gru                              0.980 ± 0.010      0.980 ± 0.010  0.06777 ± 0.02031    +0.153 ± 0.038   1.99  3/3
gru                                    0.967 ± 0.023      0.969 ± 0.022   0.1085 ± 0.03953    +0.140 ± 0.026   0.68  3/3
scaled logistic regression (baseline)  0.827 ± 0.040      0.823 ± 0.042   0.4793 ± 0.05941                 -   0.01  3/3
class prior (baseline)                 0.540 ± 0.000      0.500 ± 0.000         0.6899 ± 0                 -   0.00  3/3

std is over seeds (each seed changes the split and the model initialisation)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

The table compares each model with the baselines. To compare a stack with its own best single block, take the paired
difference per seed:

```python
gru_acc = np.array(res.scores["gru"]["accuracy"])
stack_acc = np.array(res.scores["tcn + gru"]["accuracy"])
diff = stack_acc - gru_acc
print("tcn + gru minus gru, per seed:", diff.round(3), "| mean %+.3f, spread %.3f" % (diff.mean(), diff.std(ddof=1)))
```

```text output
tcn + gru minus gru, per seed: [0.01 0.03 0.  ] | mean +0.013, spread 0.015
```

## What to take away

- A stack is **not automatically better** than one block. In the project's own benchmark
  ([Architecture builder](../ARCHITECTURE.md)) no stack beat its best single block. Here, with three seeds, the difference
  between the stack and the plain GRU is no larger than its spread: that is not enough to claim an improvement.
- The value of `sc.Architecture` is that trying the stack and measuring it takes minutes, with mistakes caught early.

## Next

[Tutorial 4](04-reproducible-experiments.md) shows how to make an experiment repeatable and trustworthy.
