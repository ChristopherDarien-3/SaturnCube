# Architecture builder: what it does and what was measured

`sc.Architecture(blocks=[...])` stacks existing sequence models as blocks inside one model. It is an ordinary
SaturnCube model: `fit / predict / evaluate / save / load`, usable in `sc.benchmark`, with the PyTorch module reachable as
`model.module`. This page says what is checked, what is not, and what a first benchmark showed. Everything here is
synthetic and small; nothing says how stacks behave on real data.

## How it works

A block is a registered sequence or attention model (`sc.available_blocks()`: rnn, lstm, gru, bidirectional variants,
ctrnn, neural_ssm, s4, mamba, plastic_rnn, cnn1d, tcn, the transformer variants, perceiver, ...). The block's options
are the model's own (`("tcn", {"n_layers": 2})`), taken through the model's `make_core()`. All blocks work on the same
`(batch, steps, hidden)` tensor; `hidden`, `readout`, `vocab_size` and the training options are set once on
`Architecture`. A block can also be a function `hidden -> nn.Module` (it must be importable at module level to survive
`save` / `load`).

```python
import saturncube as sc

model = sc.Architecture(blocks=["tcn", ("transformer_encoder", {"n_heads": 4}), "gru"], hidden=32, readout="mean")
model.summary()                      # per-block parameters, output shapes, causality
model.fit(X_train, y_train)          # X: (n, T, d) floats, or integer tokens with vocab_size=
```

## What is checked (`validate=True`, the default)

At construction the stack is run once on small random input (16 steps, with the random state left untouched) and:

- an unknown block name raises with a "did you mean"; a model that is not core-based (for example `mlp`) is refused;
  training options placed on a block (`lr`, `hidden`, ...) are refused;
- each block's output width and step count are **measured**. A block whose width differs from `hidden` (a bidirectional
  RNN doubles it) gets a `Linear` adapter before the next block (`adapt=True`), or raises with `adapt=False`;
- a block that outputs a fixed number of vectors instead of one per step (`perceiver`, `recurrent_attention`) is
  reported; `readout="all"` then raises, naming the block;
- causality is **probed**: later steps are perturbed and the earlier outputs must not change (tolerance 1e-4).
  `model.causal_` is the result for the whole stack and `model.block_info_` has it per block. Next-token training
  (`fit(tokens)`) and `generate` raise when the stack is not causal, naming the blocks that are not.

`validate=False` skips all of this. Measured causality of every block alone, with its default options: causal are
rnn, elman, lstm, gru, ctrnn, neural_ssm, s4, mamba, plastic_rnn, tcn and transformer_decoder; not causal are the
bidirectional RNNs, cnn1d, the other attention models (unless `causal=True` is passed) and the two fixed-length blocks.

## Finding a block's options

`sc.describe_block("mamba")` prints a block's options with their defaults and says which settings belong on `Architecture` instead.
Options are checked when you build the stack: an unknown name raises a `ValueError` that names the block, suggests the intended option
(including common names from other libraries, such as `d_state` for `state_dim`) and lists the valid ones.

## Custom blocks, saving and configs

- `sc.register_block("name", factory)` (or `@sc.register_block("name")`) gives a custom block a name. The factory takes the
  hidden size and the block's options and returns an `nn.Module`. A saved model refers to the block by name, so it can be loaded
  in a new process as long as the module that registers the block is imported first; otherwise loading raises "unknown block"
  and says to register it.
- A block given as a lambda or a function defined inside another function cannot be saved: `save` raises a `ValueError` naming the
  block, before writing anything. A module-level function also works but is stored by import path.
- `model.to_config()` returns a JSON-compatible dict (blocks, hidden size, readout and the other settings, no weights) and
  `Architecture.from_config(config)` rebuilds the architecture; two models built from one config start from identical weights.
  Function blocks and settings that are not JSON-compatible are refused with a message naming them.

## What is not handled

- Recurrent state is not carried across blocks, so `tbptt` is refused.
- Blocks are chained directly: there is no extra normalisation or residual connection between them (most blocks have
  residual connections inside). Every transformer-based block adds its own sinusoidal positional encoding, so a stack of
  several adds it several times.
- The probe uses random Gaussian input, one perturbation and 16 steps. It can show that a block looks ahead; it cannot
  prove that a block never does. A block with data-dependent behaviour could pass the probe and still leak.
- Only blocks of the sequence family. No vector, image or graph blocks yet, no branching or skip graphs, no
  per-block hidden sizes.

## Benchmark: stacks against their own single blocks

`scripts/bench_architecture.py` (needs scikit-learn for the baselines row): hidden 32, 40 epochs, `sc.benchmark` with 5
seeds on random stratified splits of 600 windows, T = 32, 2 channels; each seed changes the split and the
initialisation, so differences are paired.

### A. Local motif at a random position (positives hold a 5-step motif; a quarter of the negatives hold it reversed)

| model | accuracy | log loss | parameters | fit s |
|---|---|---|---|---|
| architecture: cnn1d + gru (last step) | 0.936 ± 0.019 | 0.343 ± 0.113 | 22,210 | 3.0 |
| gru | 0.932 ± 0.017 | 0.290 ± 0.127 | 6,498 | 1.5 |
| cnn1d (max pool) | 0.931 ± 0.017 | 0.289 ± 0.064 | 15,874 | 1.7 |
| tcn (max pool) | 0.928 ± 0.011 | 0.290 ± 0.045 | 25,314 | 2.9 |
| architecture: tcn + gru (max pool) | 0.924 ± 0.016 | 0.316 ± 0.109 | 31,650 | 4.5 |
| architecture: tcn + gru (last step) | 0.899 ± 0.027 | 0.475 ± 0.115 | 31,650 | 4.4 |
| scaled logistic regression *(baseline)* | 0.711 ± 0.026 | 0.684 ± 0.117 | - | 0.0 |
| class prior *(baseline)* | 0.500 ± 0.000 | 0.693 ± 0.000 | - | 0.0 |

Paired accuracy difference against the best single block (gru): cnn1d + gru +0.004 ± 0.018 (within noise), tcn + gru
(max pool) −0.008 ± 0.022 (within noise), tcn + gru (last step) −0.033 ± 0.025 (worse). **On this task no stack beat its
own best block**, and every stack costs more parameters and time.

### F. Ordered pair of two motifs (positives: motif 1 then motif 2; negatives: the opposite order) — an uninformative design

| model | accuracy | log loss | parameters | fit s |
|---|---|---|---|---|
| tcn (max pool) | 0.999 ± 0.003 | 0.006 ± 0.010 | 25,314 | 3.2 |
| architecture: tcn + gru (max pool) | 0.999 ± 0.003 | 0.006 ± 0.009 | 31,650 | 4.7 |
| architecture: tcn + gru (last step) | 0.996 ± 0.004 | 0.014 ± 0.022 | 31,650 | 4.6 |
| scaled logistic regression *(baseline)* | 0.995 ± 0.006 | 0.019 ± 0.010 | - | 0.0 |
| gru | 0.993 ± 0.000 | 0.031 ± 0.010 | 6,498 | 1.5 |
| architecture: cnn1d + gru (last step) | 0.984 ± 0.008 | 0.073 ± 0.041 | 22,210 | 3.0 |
| cnn1d (max pool) | 0.952 ± 0.012 | 0.138 ± 0.028 | 15,874 | 1.6 |
| class prior *(baseline)* | 0.507 ± 0.000 | 0.693 ± 0.000 | - | 0.0 |

A linear baseline reaches 0.995, so this task does not test whether stacking helps with order. In a separate check a
linear model on an adjacent-pair variant still scored 0.87 to 0.96, so we have **not** identified why the order leaks into
the raw features. The task is kept as measured, not repaired. Paired differences against the best single block (tcn, max
pool) are within noise except cnn1d + gru (−0.015 ± 0.009).

### What this does and does not show

Two synthetic tasks, small data, one set of block combinations and one choice of hidden size. The honest reading is:
the builder works and its checks catch real mistakes (see the tests), but **there is no evidence yet that a stack is
better than a single block**, and the one clearly different result is a stack that was worse. A task where composition
should matter (and that a linear baseline cannot solve) has not been found yet.
