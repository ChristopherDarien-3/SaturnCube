# Language models

Train a small language model on token rows, sample from it, checkpoint and resume, save a tokenizer, and carry attention state across calls. Every code block on this page is run by the project's tests and the output blocks come from a real run (seeded, CPU).

## Train on token rows

`fit_lm` takes an integer array `(rows, length)`: each row predicts its own next tokens. `sc.pack_tokens` builds rows from token streams, and a `BPETokenizer` turns text into ids.

```python
import numpy as np
import saturncube as sc

rng = np.random.default_rng(0)
starts = rng.integers(0, 8, size=160)
tokens = (starts[:, None] + np.arange(16)[None, :]) % 8      # rows that count up and wrap around
rows = sc.pack_tokens(tokens[:120], block_size=16)
model = sc.create("gru", vocab_size=8, hidden=24, seed=0, lr=0.02)
model.fit_lm(rows, val_tokens=rows[:20], max_steps=60, batch_size=16, warmup_steps=10, eval_every=30)
h = model.lm_history_
print("steps", h["steps_trained"], "| last loss %.4f" % h["loss"][-1], "| val perplexity %.3f" % h["val_ppl"][-1])
```

```text output
steps 60 | last loss 0.0038 | val perplexity 1.004
```

`lm_history_` keeps per-step loss, learning rate and gradient norm, the validation losses and perplexities, and `tokens_per_second`. `model.training_report()` reads the same run through the usual diagnostics.

## Generate

The default is greedy. `temperature`, `top_k` and `top_p` shape the sampling, `seed` makes it repeatable, `stop_ids` ends a row and `use_cache` carries the model's state instead of recomputing the prefix.

```python
prompt = np.array([[0, 1, 2, 3]])
print("greedy:", model.generate(prompt, 5).tolist())
print("sampled:", model.generate(prompt, 5, temperature=0.8, top_k=3, seed=1).tolist())
print("cached == uncached:", np.array_equal(model.generate(prompt, 5, use_cache=True), model.generate(prompt, 5)))
print("stop at 7:", model.generate(prompt, 8, stop_ids=[7], pad_id=0).tolist())
```

```text output
greedy: [[0, 1, 2, 3, 4, 5, 6, 7, 0]]
sampled: [[0, 1, 2, 3, 4, 5, 6, 7, 0]]
cached == uncached: True
stop at 7: [[0, 1, 2, 3, 4, 5, 6, 7]]
```

`use_cache=True` works for recurrent models and for causal transformers: linear attention keeps its running sums and softmax attention keeps its keys and values (`TransformerCore.stream`). Other models raise a `ValueError` instead of silently ignoring it.

## Checkpoint and resume

A checkpoint holds the model, the optimizer, the schedule, the random state and the data order as plain tensors and numbers, so a resumed run continues exactly where it stopped.

```python
first = sc.create("gru", vocab_size=8, hidden=24, seed=0, lr=0.02).fit_lm(rows, max_steps=20, batch_size=16, warmup_steps=5, stop_at_step=10, checkpoint_path="lm.ckpt")
resumed = sc.create("gru", vocab_size=8, hidden=24, seed=0, lr=0.02).fit_lm(rows, max_steps=20, batch_size=16, warmup_steps=5, resume_from="lm.ckpt")
print("first stopped at", first.lm_history_["steps_trained"], "of", first.lm_history_["max_steps"], "| resumed to", resumed.lm_history_["steps_trained"])
```

```text output
first stopped at 10 of 20 | resumed to 20
```

Resuming refuses settings that would change the schedule (learning rate, batch size, warmup, scheduler, ...) instead of silently continuing with a different one.

## Save a tokenizer

`BPETokenizer` round-trips any text through bytes; `save`/`load` use JSON, so a loaded tokenizer gives identical ids.

```python
corpus = ["def add(a, b):\n    return a + b\n", "for i in range(3):\n    print(i)\n"] * 5
tok = sc.BPETokenizer(40, special_tokens=["<pad>", "<eos>"]).train(corpus)
tok.save("tiny_bpe.json")
back = sc.BPETokenizer.load("tiny_bpe.json")
text = "def add(1, 2)"
print("ids:", tok.encode(text), "| same after load:", back.encode(text) == tok.encode(text), "| round trip:", back.decode(back.encode(text)) == text)
```

```text output
ids: [261, 32, 263, 40, 49, 44, 32, 50, 41] | same after load: True | round trip: True
```

## Carry linear-attention state

Causal linear attention processes a sequence in pieces without recomputing the prefix: the state is the pair of running sums `(S, z)`.

```python
import torch
from saturncube.attention import LinearAttention

layer = LinearAttention(16, 2, causal=True)
x = torch.randn(1, 12, 16, generator=torch.Generator().manual_seed(0))
whole = layer(x)
state, pieces = None, []
for lo, hi in [(0, 5), (5, 6), (6, 12)]:
    out, state = layer.step(x[:, lo:hi], state)
    pieces.append(out)
print("pieces == full pass:", torch.allclose(torch.cat(pieces, 1), whole, atol=1e-5), "| state:", tuple(state[0].shape))
```

```text output
pieces == full pass: True | state: (1, 2, 8, 8)
```

## Long sequences and memory

The chunked causal kernel keeps memory flat in the sequence length instead of materialising a `(steps, head, head)` tensor per position. Measured on one CPU core (1 row, width 64, 4 heads, forward + backward):

| steps | time | peak memory over the base process |
|---|---|---|
| 4,096 | 0.13 s | +25 MB |
| 8,192 | 0.28 s | +27 MB |
| 16,384 | 1.05 s | +53 MB |
| 32,768 | 4.14 s | +79 MB |

Activations still grow linearly with the length and there is no fused kernel, but 32K steps run; `pytest tests/test_attention_stream.py -k 32k` checks it.

## What is not covered yet

No fused attention kernel, no subword tokenizer inside `TextModel`, and `sc.benchmark` takes token rows (`task="lm"`), not raw text.
