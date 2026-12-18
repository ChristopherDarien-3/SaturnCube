"""Measure the modern component options (V82-7) on a small language-modelling task, 5 seeds each.

    python scripts/bench_modern_components.py

Task: rows count up cyclically from a random start (0,1,2,...,7,0,1,...), so next-token prediction is
learnable and every variant can reach a low loss; T = 16, vocab 8, 160 rows (128 train / 32 validation),
60 optimiser steps. A short budget measures how quickly each variant converges, not just where it ends.
Every variant is the same `transformer_decoder` (hidden 32, 2 layers, 4 heads, same seeds and rows), so
differences are paired and the only thing that changes is the option. The defaults are NOT changed by this
script: it prints a table and the honest reading, and the numbers go into docs/LANGUAGE_MODELS.md.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # run from a clone without installing

import numpy as np

import saturncube as sc

VARIANTS = {
    "default (sinusoid, LayerNorm, GELU, untied)": {},
    "rope": {"pos": "rope"},
    "alibi": {"pos": "alibi"},
    "no position encoding": {"pos": "none"},
    "rmsnorm": {"norm": "rmsnorm"},
    "swiglu": {"ff": "swiglu"},
    "tied embeddings": {"tie_embeddings": True},
    "rope + rmsnorm + swiglu + tied": {"pos": "rope", "norm": "rmsnorm", "ff": "swiglu", "tie_embeddings": True},
}
SEEDS = range(5)
VOCAB, T = 8, 16


def cyclic_rows(n=160, seed=0):
    """Each row counts up modulo the vocabulary from a random start."""
    start = np.random.default_rng(seed).integers(0, VOCAB, size=n)
    return (start[:, None] + np.arange(T)[None, :]) % VOCAB


def main():
    X = cyclic_rows()
    train, val = X[:128], X[128:]
    unigram = np.bincount(train.ravel(), minlength=VOCAB) / train.size
    prior = -np.mean(np.log(unigram[val.ravel()]))  # loss of a model that knows only the token frequencies
    print("unigram prior validation loss: %.4f\n" % prior)
    print("| variant | val loss | perplexity | fit s |")
    print("|---|---|---|---|")
    for name, kw in VARIANTS.items():
        losses, times = [], []
        for seed in SEEDS:
            m = sc.create("transformer_decoder", vocab_size=VOCAB, hidden=32, n_layers=2, n_heads=4, lr=3e-3, seed=seed, **kw)
            t0 = time.perf_counter()
            m.fit_lm(train, val_tokens=val, max_steps=60, batch_size=16, warmup_steps=10, eval_every=60, scheduler="cosine")
            times.append(time.perf_counter() - t0)
            losses.append(m.lm_history_["val_loss"][-1])
        losses = np.array(losses)
        print("| %s | %.4f ± %.4f | %.3f | %.2f |" % (name, losses.mean(), losses.std(ddof=1), np.exp(losses.mean()), np.mean(times)))
    print("\nOne small task, 5 seeds: a difference smaller than the spread is not evidence. The defaults stay.")


if __name__ == "__main__":
    main()
