"""sc.MLP against the same network in plain PyTorch, on synthetic classification data.

    python benchmarks/scalability.py --rows 10000 100000 1000000

Each run is a fresh process, so peak memory is not inherited from the previous one. "extra MB" is the peak
process memory minus the memory held once the data exists. Timings are reported, never used to fail."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def memory_mb():
    """(current, peak) resident memory of this process."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak", "current", "a", "b", "c", "d", "e", "f")]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.e / 2**20, c.f / 2**20  # committed memory: the working set shrinks when Windows pages out
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    try:
        with open("/proc/self/statm") as f:
            current = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:
        current = peak
    return current, peak


def worker(a):
    import torch

    import saturncube as sc
    rng = np.random.default_rng(0)
    X = rng.standard_normal((a.rows, a.features), dtype=np.float32)
    y = (X[:, :4].sum(1) > 0).astype(np.int64)
    base = memory_mb()[0]
    after_epoch = []

    class Watch(sc.TrainingCallback):
        def on_epoch_end(self, model, epoch, logs):
            after_epoch.append(memory_mb()[0])

    torch.manual_seed(0)
    start = time.perf_counter()
    if a.impl == "saturncube":
        model = sc.MLP(epochs=a.epochs, batch_size=a.batch_size, seed=0, device="cpu",
                       track_gradients=not a.no_track_gradients)
        model.fit(X, y, callbacks=[Watch()])
        train = time.perf_counter() - start
        start = time.perf_counter()
        accuracy = model.evaluate(X, y)["accuracy"]
    else:
        net = sc.MLP().build(a.features, 2)
        mean = X.mean(0)
        squares = sum(np.square(X[i:i + 8192] - mean, dtype=np.float64).sum(0) for i in range(0, a.rows, 8192))
        mu, sd = torch.from_numpy(mean), torch.from_numpy(np.sqrt(squares / a.rows).astype(np.float32) + 1e-8)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(a.epochs):
            perm = torch.randperm(a.rows)
            for i in range(0, a.rows, a.batch_size):
                idx = perm[i:i + a.batch_size]
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(net((Xt[idx] - mu) / sd), yt[idx])
                loss.backward()
                opt.step()
                loss.item()
            after_epoch.append(memory_mb()[0])
        train = time.perf_counter() - start
        start = time.perf_counter()
        net.eval()
        with torch.no_grad():
            right = sum(int((net((Xt[i:i + 4096] - mu) / sd).argmax(1) == yt[i:i + 4096]).sum())
                        for i in range(0, a.rows, 4096))
        accuracy = right / a.rows
    evaluate = time.perf_counter() - start
    print(json.dumps({"impl": a.impl, "rows": a.rows, "rows_per_s": round(a.rows * a.epochs / train),
                      "eval_s": round(evaluate, 2), "extra_mb": round(memory_mb()[1] - base),
                      "growth_mb": round(after_epoch[-1] - after_epoch[0]), "accuracy": round(accuracy, 4)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, nargs="+", default=[10_000, 100_000])
    p.add_argument("--features", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--impl", choices=["pytorch", "saturncube"], help=argparse.SUPPRESS)
    p.add_argument("--no-track-gradients", action="store_true", help="run sc.MLP without gradient-norm tracking")
    p.add_argument("--json", help="also write the results to this file")
    a = p.parse_args()
    if a.impl:
        a.rows = a.rows[0]
        return worker(a)
    results = []
    for rows in a.rows:
        for impl in ("pytorch", "saturncube"):
            command = [sys.executable, os.path.abspath(__file__), "--impl", impl, "--rows", str(rows), "--features",
                       str(a.features), "--batch-size", str(a.batch_size), "--epochs", str(a.epochs)]
            if a.no_track_gradients:
                command.append("--no-track-gradients")
            run = subprocess.run(command, capture_output=True, text=True)
            if run.returncode:
                sys.exit("%s with %d rows failed:\n%s" % (impl, rows, run.stderr[-3000:]))
            results.append(json.loads(run.stdout.splitlines()[-1]))
            print(results[-1], flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
