"""Measure SaturnCube's own training overhead against a plain PyTorch loop.

    python scripts/profile_overhead.py [--repeat 7]

Times the same tiny classifier and the same data through:
    raw           forward, loss, backward, optimizer step - the loop everyone writes
    trainer       sc.Trainer with the same step
    trainer_full  Trainer with clipping, an EMA target and validation (the VisionLab setup)
and prints milliseconds per step and the ratio to the raw loop. The model is tiny on purpose: the
difference is the framework's own cost, not the model's, so it is the worst case for the ratio.
"""
import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # LESSONS: an outside script pins the repo root

import torch
import torch.nn as nn

import saturncube as sc

BATCHES = 20
EPOCHS = 3


def make_model():
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 2))


def make_data(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(64, 32, generator=g), torch.randint(0, 2, (64,), generator=g)) for _ in range(BATCHES)]


def raw(data):
    model, opt = make_model(), None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        for x, y in data:
            opt.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            opt.step()


def trainer(data):
    model = make_model()
    loop = sc.Trainer(model, optimizer="adamw", lr=1e-3)

    def step(batch):
        x, y = batch
        return {"loss": nn.functional.cross_entropy(model(x), y)}

    loop.fit(data, step, epochs=EPOCHS)


def trainer_extras(data):
    model, target = make_model(), make_model()
    loop = sc.Trainer(model, optimizer="adamw", lr=1e-3, clip_grad_norm=1.0, ema=sc.EMA(model, target, decay=0.99))

    def step(batch):
        x, y = batch
        return {"loss": nn.functional.cross_entropy(model(x), y)}

    loop.fit(data, step, epochs=EPOCHS)


def trainer_full(data):
    model, target = make_model(), make_model()
    loop = sc.Trainer(model, optimizer="adamw", lr=1e-3, clip_grad_norm=1.0,
                      ema=sc.EMA(model, target, decay=0.99))

    def step(batch):
        x, y = batch
        return {"loss": nn.functional.cross_entropy(model(x), y)}

    loop.fit(data, step, epochs=EPOCHS, val_batches=data)


def timeit(fn, *args, repeat=7):
    fn(*args)  # warm up (the first run pays torch's start-up)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Measure SaturnCube's training overhead.")
    ap.add_argument("--repeat", type=int, default=7, help="timed runs per row (the median is reported)")
    args = ap.parse_args(argv)
    data = make_data()
    rows = [("raw", raw), ("trainer", trainer), ("trainer_extras", trainer_extras), ("trainer_full", trainer_full)]
    print("torch %s, %d threads, %d batches x %d epochs, median of %d runs"
          % (torch.__version__, torch.get_num_threads(), BATCHES, EPOCHS, args.repeat))
    base = None
    for name, fn in rows:
        ms = timeit(fn, data, repeat=args.repeat)
        base = base or ms
        print("%-13s %8.2f ms   %.2fx the raw loop" % (name, ms, ms / base))
    return 0


if __name__ == "__main__":
    sys.exit(main())
