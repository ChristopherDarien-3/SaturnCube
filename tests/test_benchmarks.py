import json
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import render  # noqa: E402
import run as bench  # noqa: E402
import suites  # noqa: E402

import saturncube as sc  # noqa: E402


# ---------------------------------------------------------------------------------- suites ---
@pytest.mark.parametrize("key,shape", [("iris", (150, 4)), ("wine", (178, 13)), ("breast_cancer", (569, 30)), ("digits", (1797, 64)),
                                       ("digits_images", (1797, 8, 8)), ("diabetes", (442, 10))])
def test_the_bundled_suites_load_offline_with_the_documented_shapes(key, shape):
    X, y = suites.SUITES[key]["load"]()
    assert X.shape == shape and len(y) == shape[0] and X.dtype == np.float32


def test_every_model_a_suite_names_is_registered():
    names = set(sc.available())
    for key, spec in suites.SUITES.items():
        for label, model in spec["models"].items():
            assert (model if isinstance(model, str) else model[0]) in names, (key, label)


def test_only_suites_that_need_no_download_run_by_default():
    assert set(suites.DEFAULT_SUITES) == {"iris", "wine", "breast_cancer", "digits", "digits_images", "diabetes"}
    assert all(suites.SUITES[k]["network"] for k in ("mnist", "fashion_mnist", "california_housing"))


def test_the_download_loaders_convert_their_data_correctly_with_a_stand_in_fetcher(monkeypatch):
    import sklearn.datasets as d
    raw = np.arange(10 * 784, dtype="float64").reshape(10, 784) % 256
    monkeypatch.setattr(d, "fetch_openml", lambda *a, **k: types.SimpleNamespace(data=raw, target=np.array(list("0123456789"))))
    X, y = suites.SUITES["mnist"]["load"]()
    assert X.dtype == np.float32 and X.max() <= 1.0 and y.dtype == np.int64 and list(y) == list(range(10))
    monkeypatch.setattr(d, "fetch_california_housing", lambda *a, **k: types.SimpleNamespace(data=np.ones((5, 8)), target=np.arange(5.0)))
    X, y = suites.SUITES["california_housing"]["load"]()
    assert X.dtype == np.float32 and y.dtype == np.float32 and X.shape == (5, 8)


def test_a_download_suite_runs_end_to_end_on_stand_in_data():
    r = np.random.default_rng(0)
    X = r.random((120, 784)).astype("float32")
    y = (X[:, 0] > 0.5).astype("int64")
    out = bench.run_suite("mnist", seeds=2, epochs=1, isolate=False, loader=lambda: (X, y), only=["mlp"])
    assert out["suite"] == "mnist" and [m["model"] for m in out["models"]] == ["mlp"] and out["shape"] == [120, 784]
    assert out["models"][0]["n_ok"] == 2 and len(out["baselines"]) == 2


# ----------------------------------------------------------------------------------- runner ---
def test_a_model_runs_in_its_own_process_and_reports_time_parameters_memory_and_hardware():
    out = bench.run_suite("iris", seeds=2, epochs=3, only=["mlp", "naive_bayes"])
    by = {m["model"]: m for m in out["models"]}
    assert set(by) == {"mlp", "naive_bayes"} and by["mlp"]["n_params"] > 0 and by["naive_bayes"]["n_params"] is None
    assert by["mlp"]["peak_rss_mb"] >= by["mlp"]["rss_after_data_mb"] > 0 and by["mlp"]["fit_seconds"] > 0     # >=: a tiny run may not grow resident memory
    hw = out["hardware"]
    assert {"platform", "cpu", "cpu_count", "python", "torch", "numpy", "saturncube", "device"} <= set(hw) and hw["saturncube"] == sc.__version__
    assert out["seeds"] == 2 and {b["model"] for b in out["baselines"]} == {"scaled logistic regression", "class prior"}


def test_a_worker_that_crashes_is_kept_as_a_failed_row_not_dropped():
    results = [{"label": "ok", "rows": [{"model": "ok", "baseline": False, "accuracy_mean": 0.9, "accuracy_std": 0.0, "delta_mean": 0.0, "delta_std": 0.0,
                                         "fit_seconds": 0.1, "n_ok": 1, "n_runs": 1}], "n_params": 5, "peak_rss_mb": 700.0, "rss_after_data_mb": 600.0,
                "errors": {}, "shape": [10, 2], "metric": "accuracy", "notes": []},
               {"label": "crashed", "rows": [], "failed": "Traceback ... boom"}]
    out = bench.assemble("iris", results, 1, None, 1.0, {})
    assert [m["model"] for m in out["models"]] == ["ok", "crashed"] and out["models"][1]["failed"].endswith("boom")


# ------------------------------------------------------------------------------------ the page ---
@pytest.mark.parametrize("mean,std,expected", [(0.05, 0.02, "ahead"), (-0.05, 0.02, "behind"), (0.02, 0.02, "within noise"), (-0.019, 0.02, "within noise"),
                                               (0.0, 0.0, "within noise"), (float("nan"), float("nan"), None)])
def test_the_noise_rule_matches_the_marker_in_sc_benchmark(mean, std, expected):
    assert render.verdict({"delta_mean": mean, "delta_std": std}) == expected


def test_the_committed_page_matches_the_committed_results():
    assert render.main(["--check"]) == 0, "run: python benchmarks/render.py"


def test_every_result_file_is_on_the_page_with_its_hardware_and_the_unrun_suites_listed():
    text = open(os.path.join(ROOT, "docs", "BENCHMARKS.md"), encoding="utf-8").read()
    for key in suites.DEFAULT_SUITES:
        assert suites.SUITES[key]["title"] in text, key
    hw = json.load(open(os.path.join(ROOT, "benchmarks", "results", "iris.json")))["hardware"]
    assert hw["cpu"] in text and hw["torch"] in text
    for key in ("mnist", "fashion_mnist", "california_housing"):
        assert "--suite %s" % key in text
    assert "no results are published for them" in text and "including where the neural models do not win" in text
    assert "nan" not in text.lower().replace("naive_bayes", "").replace("not", "")


def test_the_page_shows_ties_failures_and_the_memory_floor(tmp_path):
    row = lambda name, acc, d, s: {"model": name, "baseline": False, "accuracy_mean": acc, "accuracy_std": 0.01, "log_loss_mean": 0.3, "log_loss_std": 0.1,
                                   "delta_mean": d, "delta_std": s, "fit_seconds": 0.2, "n_ok": 3, "n_runs": 3, "n_params": 100, "peak_rss_mb": 800.0,
                                   "rss_after_data_mb": 700.0}
    base = {"model": "class prior", "baseline": True, "accuracy_mean": 0.3, "accuracy_std": 0.0, "log_loss_mean": 1.1, "log_loss_std": 0.0, "delta_mean": float("nan"),
            "delta_std": float("nan"), "fit_seconds": 0.0, "n_ok": 3, "n_runs": 3}
    res = {"suite": "x", "title": "Toy", "task": "classification", "source": "made up", "shape": [10, 2], "seeds": 3, "metric": "accuracy", "notes": ["a note"],
           "models": [row("a", 0.9, 0.05, 0.01), row("b", 0.9, 0.0, 0.01), {"model": "c", "failed": "boom\nline two"}], "baselines": [base],
           "hardware": {}, "date": "2026-01-01"}
    text = "\n".join(render.suite_section(res))
    assert "Best accuracy: a, b (0.900; a tie to three decimals)" in text and "Ahead of the best baseline beyond noise: a" in text
    assert "| c | failed |" in text and "Failed to run: c" in text and "- note: a note" in text
    res["models"][1]["peak_rss_mb"] = 850.0                      # b uses 150 MB above start, a uses 100: the floor is the smaller
    assert render.memory_floor([res]) == 100.0
