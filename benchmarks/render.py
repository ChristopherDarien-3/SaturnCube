"""Render docs/BENCHMARKS.md from benchmarks/results/*.json.

    python benchmarks/render.py            # rewrite docs/BENCHMARKS.md
    python benchmarks/render.py --check    # exit 1 if the page does not match the results

Every number and every reading sentence on the page is computed from the JSON results; nothing is typed by hand.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import suites as _suites  # noqa: E402

PRIMARY = {"classification": ("accuracy", "log_loss", "accuracy", "log loss"), "regression": ("r2", "rmse", "R²", "RMSE")}
ORDER = ["iris", "wine", "breast_cancer", "digits", "digits_images", "diabetes"]


def _f(x, digits=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else ("%.*f" % (digits, x))


def _pm(mean, std, digits=3):
    return "%s ± %s" % (_f(mean, digits), _f(std, digits))


def verdict(row):
    """'ahead', 'behind' or 'within noise' against the best baseline, by the same rule sc.benchmark uses for its ~ marker."""
    d, s = row.get("delta_mean"), row.get("delta_std")
    if d is None or s is None or math.isnan(d) or math.isnan(s):
        return None
    if abs(d) <= s:
        return "within noise"
    return "ahead" if d > 0 else "behind"


def memory_floor(results):
    """The smallest 'memory above start' of any model on the page: overhead of the benchmark harness itself, not of a model."""
    vals = [max(0.0, r["peak_rss_mb"] - r["rss_after_data_mb"]) for res in results for r in res["models"] if not r.get("failed") and r.get("peak_rss_mb") is not None]
    return min(vals) if vals else 0.0


def suite_section(res):
    prim, sec, prim_label, sec_label = PRIMARY[res["task"]]
    lines = ["## %s" % res["title"], "", "%s. %d seeds." % (res["source"], res["seeds"]), ""]
    lines += ["| model | %s | %s | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |" % (prim_label, sec_label), "|---|---|---|---|---|---|---|---|"]
    for row in res["models"] + res["baselines"]:
        if row.get("failed"):
            lines.append("| %s | failed | | | | | | %s |" % (row["model"], row["failed"].replace("\n", " ")[:120]))
            continue
        base = row.get("baseline")
        v = verdict(row)
        delta = "-" if base or v is None else "%+.3f ± %.3f%s" % (row["delta_mean"], row["delta_std"], " ~" if v == "within noise" else "")
        mem = "-" if base or row.get("peak_rss_mb") is None else _f(max(0.0, row["peak_rss_mb"] - row["rss_after_data_mb"]), 1)
        params = "-" if base or row.get("n_params") is None else "{:,}".format(int(row["n_params"]))
        label = row["model"] + (" *(baseline)*" if base else "")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d |" % (label, _pm(row[prim + "_mean"], row[prim + "_std"]), _pm(row[sec + "_mean"], row[sec + "_std"]),
                                                                         delta, _f(row["fit_seconds"], 3), params, mem, row["n_ok"], row["n_runs"]))
    models = [r for r in res["models"] if not r.get("failed")]
    ahead = [r["model"] for r in models if verdict(r) == "ahead"]
    behind = [r["model"] for r in models if verdict(r) == "behind"]
    noise = [r["model"] for r in models if verdict(r) == "within noise"]
    sign = -1 if prim == "rmse" else 1
    top = max(sign * r[prim + "_mean"] for r in models + res["baselines"])
    best = [r for r in models + res["baselines"] if abs(sign * r[prim + "_mean"] - top) < 5e-4]
    reading = ["**Reading.** Best %s: %s (%s%s). " % (prim_label, ", ".join(r["model"] for r in best), _f(best[0][prim + "_mean"]), "; a tie to three decimals" if len(best) > 1 else "")]
    reading.append("Ahead of the best baseline beyond noise: %s. " % (", ".join(ahead) if ahead else "none"))
    reading.append("Behind it beyond noise: %s. " % (", ".join(behind) if behind else "none"))
    reading.append("Within noise of it: %s." % (", ".join(noise) if noise else "none"))
    failed = [r["model"] for r in res["models"] if r.get("failed")]
    if failed:
        reading.append(" Failed to run: %s." % ", ".join(failed))
    lines += ["", "".join(reading), ""]
    for note in res.get("notes", []):
        lines.append("- note: " + note)
    return lines


def render(results):
    hw = results[0]["hardware"] if results else {}
    dates = sorted({r["date"] for r in results})
    L = ["# Benchmarks", "",
         "Results of `benchmarks/run.py` on small datasets that ship with scikit-learn, so that anyone can reproduce them without a download. "
         "They are published to show how SaturnCube models compare with simple baselines, **including where the neural models do not win**. "
         "This page is generated from `benchmarks/results/*.json` by `benchmarks/render.py`.", "",
         "## Method", "",
         "- Each model is trained and tested once per seed (%s seeds). A seed changes both the train/test split and the initial weights, "
         "so the `±` is the spread over seeds. The split holds out 25%% of the rows for testing (stratified by class for classification), "
         "which is `sc.benchmark`'s default." % ", ".join(sorted({str(r["seeds"]) for r in results})),
         "- **vs best baseline** is the paired difference, over the same splits, against the better of the two baselines (a scaled logistic "
         "or ridge regression, and a class-prior or train-mean model). A `~` means the difference is no larger than its own spread: "
         "within noise, not a win.",
         "- Neural models use their own default settings (for example 60 epochs); nothing was tuned per dataset. The classical learners "
         "(`decision_tree`, `naive_bayes`, `random_forest`) are SaturnCube's own NumPy implementations, also at defaults.",
         "- **Memory above start** is the increase in the process's peak resident memory over its level after SaturnCube, PyTorch and the data "
         "were loaded (about %d MB here, not counted). Each model runs in its own process. Even the NumPy-only classical learners show about "
         "%d MB: that is the benchmark harness itself (baselines, evaluation), so compare models with each other, not with zero."
         % (round(results[0]["models"][0]["rss_after_data_mb"], -1) if results else 0, round(memory_floor(results))),
         "- Failures are kept: a model that fails to run is shown as failed, not dropped.", "",
         "**Hardware and software** (one machine, CPU only): %s; %s, %s logical core(s), %s GB RAM; Python %s, PyTorch %s, NumPy %s, SaturnCube %s. Run on %s."
         % (hw.get("platform"), hw.get("cpu"), hw.get("cpu_count"), hw.get("ram_gb"), hw.get("python"), hw.get("torch"), hw.get("numpy"), hw.get("saturncube"), ", ".join(dates)), ""]
    for res in results:
        L += suite_section(res)
    not_run = [(k, v) for k, v in _suites.SUITES.items() if v["network"]]
    L += ["## Defined but not run", "",
          "These suites need a download, which the maintainers' environment did not have, so **no results are published for them**. "
          "Their code path is tested with stand-in data. Run them yourself and open an issue with the numbers:", ""]
    for key, spec in not_run:
        L.append("- `python benchmarks/run.py --suite %s` — %s" % (key, spec["source"]))
    L += ["", "Also **not done**: a real time-series dataset (none ships with scikit-learn), GPU timings, memory measured on the GPU, and "
          "experiments with tuned hyperparameters. The datasets here are tiny: do not generalise the rankings to larger problems.", "",
          "## Reproduce", "", "```bash no-run", "python benchmarks/run.py --all --seeds 5      # about six minutes on one CPU core",
          "python benchmarks/render.py                  # rewrite this page from the results", "```", ""]
    return "\n".join(L)


def load_results():
    found = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "benchmarks" / "results").glob("*.json")}
    return [found[k] for k in ORDER if k in found] + [v for k, v in sorted(found.items()) if k not in ORDER]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    text = render(load_results())
    target = ROOT / "docs" / "BENCHMARKS.md"
    if "--check" in argv:
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            print("docs/BENCHMARKS.md is out of date: run python benchmarks/render.py")
            return 1
        print("docs/BENCHMARKS.md is up to date")
        return 0
    target.write_text(text, encoding="utf-8")
    print("wrote", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
