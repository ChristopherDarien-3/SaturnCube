# What is verified

SaturnCube is alpha. "Verified" here means one narrow thing: with the same weights and input, the module gives the same
output as an independent reference, within floating-point tolerance. It does not show that a model learns well, scales, or
reproduces a paper.

## Compared with a reference (`tests/test_reference_parity.py`)

| Component | Reference | Not covered |
|---|---|---|
| `RMSNorm` | `torch.nn.RMSNorm` (where PyTorch has it) | |
| `MultiHeadAttention`, full and causal | `torch.nn.MultiheadAttention` | grouped-query, cross-attention, RoPE, KV cache |
| `LinearAttention`, full and causal | the direct quadratic formula | streaming state |
| `Architecture(["lstm", "gru"])` | the same network written by hand | other blocks, adapters, training |

## Composed architectures (`tests/test_composition_parity.py`)

| Check | Covers |
|---|---|
| Outputs and gradients equal the stack written out block by block | every name in `sc.available_blocks()`, stacked with one custom block |
| `fit()` takes the same Adam steps as a hand-written loop | `rnn`, `lstm` and `gru` with a custom block; one batch, no validation split, CPU |

The first check tests how blocks are wired together, not whether each block is implemented correctly.

## Not verified against a reference

Everything else. Other tests check that models run, save, load and learn small synthetic tasks, which is weaker evidence.

## Overhead

`benchmarks/scalability.py` compares `sc.MLP` with a plain PyTorch loop. Three runs of 0.9.2 on one Windows CPU at
1,000,000 rows x 128 features had `sc.MLP` 23% to 26% slower, with 17 to 23 MB more memory. Gradient-norm tracking is a
suspected cause; run with `--no-track-gradients` to measure it on your machine. Nothing here covers GPUs.
