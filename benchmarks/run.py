"""Run a benchmark suite and write its results as JSON.

    python benchmarks/run.py --suite iris --seeds 5            # one suite -> benchmarks/results/iris.json
    python benchmarks/run.py --all --seeds 5                   # every suite that needs no download
    python benchmarks/run.py --suite mnist --seeds 3           # needs a network connection (OpenML)

Every model runs in its own process, so the peak memory reported is that model's, not the whole run's. Baselines (a scaled
logistic or ridge regression, and a class-prior or train-mean model) are always included. Failures are kept in the results.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import suites as _suites  # noqa: E402


def _rss_mb():
    """Peak resident memory of this process in MB, or None where it cannot be measured.
    POSIX reads resource; Windows reads the peak working set through psapi (no extra dependency)."""
    try:
        import resource
    except ImportError:  # Windows
        try:
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            psapi, kernel32 = ctypes.windll.psapi, ctypes.windll.kernel32
            # explicit prototypes: the default c_int would truncate the 64-bit process handle
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / 2 ** 20, 1)
        except (AttributeError, OSError):  # not Windows after all, or a blocked call
            pass
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def hardware():
    import numpy
    import torch
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError, AttributeError):  # no sysconf (Windows): ask the memory-status API instead
        ram = None
        if sys.platform == "win32":
            try:
                import ctypes

                class _MemStatus(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

                status = _MemStatus()
                status.dwLength = ctypes.sizeof(status)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    ram = round(status.ullTotalPhys / 1024 ** 3, 1)
            except (AttributeError, OSError):
                ram = None
    import saturncube
    return {"platform": platform.platform(), "cpu": cpu or "unknown", "cpu_count": os.cpu_count(), "ram_gb": ram,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__, "saturncube": saturncube.__version__}


def _label_and_kwargs(spec):
    return (spec, {}) if isinstance(spec, str) else (spec[0], dict(spec[1]))


def run_model(suite_key, label, seeds, epochs, loader=None):
    """Benchmark ONE model on a suite (called in a worker process). Returns {'rows': [...], 'n_params', 'peak_rss_mb', ...}."""
    import numpy as np
    import saturncube as sc
    spec = _suites.SUITES[suite_key]
    X, y = (loader or spec["load"])()
    rss_after_data = _rss_mb()
    model_spec = spec["models"][label]
    res = sc.benchmark({label: model_spec}, X, y, seeds=seeds, epochs=epochs, show=False, baselines=True)
    n_params = None
    name, kwargs = _label_and_kwargs(model_spec)
    try:
        m = sc.create(name, seed=0, **kwargs)
        if hasattr(m, "fit") and not isinstance(m, type):
            m.fit(X[: min(len(X), 200)], y[: min(len(y), 200)], **({"epochs": 1} if "epochs" in m.__init__.__code__.co_varnames or True else {}))
        n_params = getattr(m, "n_params", None)
    except Exception:  # classical learners have no parameter count
        n_params = None
    scores = {k: {m: np.asarray(v).tolist() for m, v in d.items()} for k, d in res.scores.items()}
    return {"label": label, "rows": res.to_rows(), "scores": scores, "n_params": n_params, "peak_rss_mb": _rss_mb(),
            "rss_after_data_mb": rss_after_data, "errors": {k: list(map(str, v)) if isinstance(v, (list, tuple)) else str(v) for k, v in res.errors.items() if v},
            "notes": list(res.notes) if hasattr(res, "notes") else [], "shape": list(X.shape), "metric": res.metric}


def _worker(args):
    out = run_model(args.suite, args.model, args.seeds, args.epochs)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, default=float)


def run_suite(suite_key, seeds=5, epochs=None, isolate=True, loader=None, timeout=1500, only=None):
    """Run every model of a suite (or just those named in `only`). isolate=True: one subprocess per model (measures per-model memory)."""
    spec = _suites.SUITES[suite_key]
    results, t0 = [], time.time()
    for label in [k for k in spec["models"] if only is None or k in only]:
        if isolate and loader is None:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "r.json")
                cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", "--suite", suite_key, "--model", label,
                       "--seeds", str(seeds), "--out", out] + (["--epochs", str(epochs)] if epochs else [])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                if proc.returncode != 0 or not os.path.exists(out):
                    results.append({"label": label, "rows": [], "failed": (proc.stderr or proc.stdout)[-800:]})
                    continue
                results.append(json.load(open(out, encoding="utf-8")))
        else:
            results.append(run_model(suite_key, label, seeds, epochs, loader))
    return assemble(suite_key, results, seeds, epochs, time.time() - t0, hardware())


def assemble(suite_key, results, seeds, epochs, seconds, hw):
    spec = _suites.SUITES[suite_key]
    models, baselines, notes, shape, metric = [], [], [], None, None
    for r in results:
        if r.get("failed"):
            models.append({"model": r["label"], "failed": r["failed"]})
            continue
        shape, metric = r["shape"], r["metric"]
        for row in r["rows"]:
            if row.get("baseline"):
                if row["model"] not in {b["model"] for b in baselines}:
                    baselines.append(row)
            else:
                models.append({**row, "n_params": r["n_params"], "peak_rss_mb": r["peak_rss_mb"], "rss_after_data_mb": r["rss_after_data_mb"],
                               "errors": r["errors"].get(row["model"])})
        notes += [n for n in r.get("notes", []) if n not in notes]
    return {"suite": suite_key, "title": spec["title"], "task": spec["task"], "source": spec["source"], "shape": shape, "metric": metric,
            "seeds": seeds, "epochs": epochs, "models": models, "baselines": baselines, "notes": notes, "hardware": hw,
            "date": _dt.date.today().isoformat(), "seconds": round(seconds, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(_suites.SUITES))
    ap.add_argument("--all", action="store_true", help="every suite that needs no download")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=None, help="default: each model's own default")
    ap.add_argument("--out", default=None, help="output file (worker) or directory (default benchmarks/results)")
    ap.add_argument("--only", default=None, help="comma-separated model labels to run (default: every model of the suite)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return _worker(a)
    keys = _suites.DEFAULT_SUITES if a.all else [a.suite]
    if not keys or keys == [None]:
        ap.error("give --suite NAME or --all")
    outdir = pathlib.Path(a.out or ROOT / "benchmarks" / "results")
    outdir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        print("running", key, "...", flush=True)
        result = run_suite(key, a.seeds, a.epochs, only=a.only.split(",") if a.only else None)
        (outdir / ("%s.json" % key)).write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
        print("  wrote", outdir / ("%s.json" % key), "in", result["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
