"""Attention cost across sequence lengths: full, local, sparse, linear and FlexAttention, 5 seeds each, with the
hardware recorded.

    python benchmarks/attention_cost.py                 # prints a Markdown table
    python benchmarks/attention_cost.py --out cost.json # also writes the raw numbers

Each (variant, length) runs in its own process, so the peak memory is that measurement's and not the run's.
A seed only changes the random input; every seed is timed and the table shows mean ± std over the 5.
The normal path measures one forward + backward of a 2-layer TransformerCore (2 rows, width 64, 4 heads);
the FlexAttention row is inference only (forward), because PyTorch does not support its backward on the CPU.
These numbers are for this machine: read the hardware line before comparing anything.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

VARIANTS = {
    "full causal": {"attention": "full", "causal": True},
    "local (window 64)": {"attention": "local", "window": 64, "causal": True},
    "sparse (window 64, stride 8)": {"attention": "sparse", "window": 64, "stride": 8, "causal": True},
    "linear": {"attention": "linear", "causal": True},
    "flex (full causal, inference)": {"attention": "full", "causal": True, "flex": True},
}
LENGTHS = (128, 512, 2048)
SEEDS = 5
INFERENCE_ONLY = {"flex (full causal, inference)"}


def _worker(variant, length, out):
    import torch
    from saturncube.attention import TransformerCore
    import run as bench
    length = int(length)
    inference = variant in INFERENCE_ONLY
    core = TransformerCore(64, 2, 4, **VARIANTS[variant])
    times = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        x = torch.randn(2, length, 64, requires_grad=not inference)
        t0 = time.perf_counter()
        if inference:
            with torch.no_grad():
                core(x)
        else:
            core(x).pow(2).mean().backward()
        times.append(time.perf_counter() - t0)
    pathlib.Path(out).write_text(json.dumps({"variant": variant, "length": length, "seconds": times,
                                            "peak_rss_mb": bench._rss_mb(), "inference_only": inference}), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="write the raw per-seed numbers here (JSON)")
    ap.add_argument("--worker", nargs=3, metavar=("VARIANT", "LENGTH", "OUT"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return _worker(*a.worker)
    import run as bench
    hw = bench.hardware()
    rows = []
    for variant in VARIANTS:
        for length in LENGTHS:
            out = ROOT / ("attention_cost_%d_%s.json" % (length, abs(hash(variant))))
            r = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", variant, str(length), str(out)],
                               capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
            if r.returncode != 0 or not out.exists():
                rows.append({"variant": variant, "length": length, "failed": (r.stderr or r.stdout)[-400:]})
                continue
            data = json.loads(out.read_text(encoding="utf-8"))
            out.unlink()
            data["seconds"] = [float(s) for s in data["seconds"]]
            rows.append(data)
            print("ran %-32s T=%-5d %.3f ± %.3f s" % (variant, length, sum(data["seconds"]) / len(data["seconds"]), float(__import__("numpy").std(data["seconds"], ddof=1))), flush=True)
    print("\nHardware: %s; %s, %s logical core(s), %s GB RAM; Python %s, PyTorch %s, SaturnCube %s\n"
          % (hw["platform"], hw["cpu"], hw["cpu_count"], hw["ram_gb"], hw["python"], hw["torch"], hw["saturncube"]))
    print("| attention | T | forward+backward s (5 seeds) | peak RSS MB |")
    print("|---|---|---|---|")
    for r in rows:
        if "failed" in r:
            print("| %s | %d | failed | %s |" % (r["variant"], r["length"], r["failed"].replace("|", "/").replace("\n", " ")[:80]))
            continue
        secs = r["seconds"]
        mean = sum(secs) / len(secs)
        std = (sum((s - mean) ** 2 for s in secs) / (len(secs) - 1)) ** 0.5
        print("| %s%s | %d | %.4f ± %.4f | %s |" % (r["variant"], " (forward only)" if r["inference_only"] else "", r["length"], mean, std, r["peak_rss_mb"]))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"hardware": hw, "rows": rows}, indent=2), encoding="utf-8")
        print("\nraw numbers: %s" % a.out)


if __name__ == "__main__":
    sys.exit(main())
