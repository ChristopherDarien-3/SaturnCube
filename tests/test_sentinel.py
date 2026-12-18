import json
import os
import subprocess
import sys
import textwrap

import pytest

from saturncube_sentinel import cli, diagnose as dg, regress, report as rp
from saturncube_sentinel.runner import clean_env, run_tests
from saturncube_sentinel.simulate import list_models, simulate
from saturncube_sentinel.static import run_static

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write(base, rel, text):
    path = os.path.join(str(base), rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent(text))
    return path


def mini_repo(tmp_path, **files):
    write(tmp_path, "pyproject.toml", """
        [project]
        name = "demo"
        dynamic = ["version"]
        dependencies = ["numpy>=1.22"]
        [project.optional-dependencies]
        extra = ["pandas>=1.5"]
        [tool.setuptools.dynamic]
        version = { attr = "demo.__version__" }
    """)
    write(tmp_path, "demo/__init__.py", '__version__ = "1.2.0"\n')
    write(tmp_path, "CHANGELOG.md", "# Changelog\n\n## 1.2.0\n- first\n")
    for key, text in files.items():           # demo__core -> demo/core.py ; pkg__INIT -> pkg/__init__.py
        rel = (key.replace("__", "/") + ".py").replace("/INIT.py", "/__init__.py")
        write(tmp_path, rel, text)
    return str(tmp_path)


def levels(result, check=None):
    return [(f["level"], f["check"]) for f in result["findings"] if check in (None, f["check"])]


# ----------------------------------------------------------------------------------- static ---
def test_a_clean_repository_has_no_findings(tmp_path):
    repo = mini_repo(tmp_path, demo__core="import numpy as np\n")
    assert run_static(repo)["findings"] == []


def test_syntax_errors_are_failures_naming_the_file(tmp_path):
    repo = mini_repo(tmp_path, demo__broken="def f(:\n    pass\n")
    f = [x for x in run_static(repo)["findings"] if x["check"] == "syntax"]
    assert len(f) == 1 and f[0]["level"] == "fail" and f[0]["path"].endswith("broken.py")


def test_files_matching_a_forbidden_pattern_fail(tmp_path):
    repo = mini_repo(tmp_path, tests__test_old_stuff="x = 1\n")
    assert levels(run_static(repo, ["tests/test_old_*.py"]), "forbidden_file") == [("fail", "forbidden_file")]
    assert levels(run_static(repo, ["tests/other_*.py"]), "forbidden_file") == []


def test_dependency_rules(tmp_path):
    repo = mini_repo(tmp_path,
                     demo__a="import requests\n",                     # undeclared, imported at module level: fail
                     demo__b="def f():\n    import yaml\n",           # undeclared, lazy: warn
                     demo__c="import pandas\n",                       # optional dependency imported at module level: fail
                     demo__d="def f():\n    import pandas\n",         # optional and lazy: fine
                     demo__e="try:\n    import tomli\nexcept ImportError:\n    tomli = None\n",   # guarded: ignored
                     demo__f="import os, sys\nfrom . import a\nimport demo\n")                      # stdlib and own package: fine
    got = {(f["path"].replace(os.sep, "/"), f["level"]) for f in run_static(repo)["findings"] if f["check"] == "dependencies"}
    assert got == {("demo/a.py", "fail"), ("demo/b.py", "warn"), ("demo/c.py", "fail")}


def test_version_drift_between_package_and_changelog_fails(tmp_path):
    repo = mini_repo(tmp_path)
    write(repo, "CHANGELOG.md", "# Changelog\n\n## 1.3.0\n- newer\n\n## 1.2.0\n- first\n")
    f = [x for x in run_static(repo)["findings"] if x["check"] == "version"]
    assert len(f) == 1 and f[0]["level"] == "fail" and "1.3.0" in f[0]["message"] and "1.2.0" in f[0]["message"]


def test_another_package_with_its_own_version_is_not_drift(tmp_path):
    repo = mini_repo(tmp_path)
    write(repo, "othertool/__init__.py", '__version__ = "0.0.1"\n')
    assert levels(run_static(repo), "version") == []


# ------------------------------------------------------------------------------------ runner ---
def test_runner_counts_passes_failures_and_keeps_the_messages(tmp_path):
    repo = mini_repo(tmp_path, tests__test_a="""
        import pytest
        def test_ok(): assert True
        def test_bad(): assert 1 + 1 == 3, "arithmetic broke"
        @pytest.mark.skip(reason="no")
        def test_skipped(): pass
    """)
    r = run_tests(repo, "full", timeout=120)
    assert r["counts"] == {"passed": 1, "failed": 1, "error": 0, "skipped": 1} and r["exit_code"] == 1
    bad = [p for p in r["problems"] if p["outcome"] == "failed"][0]
    assert "test_bad" in bad["id"] and "arithmetic broke" in bad["message"]


def test_runner_quick_tier_skips_slow_tests(tmp_path):
    repo = mini_repo(tmp_path, tests__test_a="""
        import pytest
        def test_fast(): pass
        @pytest.mark.slow
        def test_slow(): assert False
    """)
    write(repo, "pytest.ini", "[pytest]\nmarkers = slow: slow tests\n")
    assert run_tests(repo, "quick", timeout=120)["counts"]["passed"] == 1
    assert run_tests(repo, "full", timeout=120)["counts"]["failed"] == 1


def test_runner_reports_a_timeout_and_a_collection_crash(tmp_path):
    repo = mini_repo(tmp_path, tests__test_a="import time\ndef test_hang():\n    time.sleep(60)\n")
    r = run_tests(repo, "full", timeout=3)
    assert r["timed_out"] and r["problems"][0]["id"] == "<pytest run>" and "timed out" in r["problems"][0]["message"]
    repo2 = mini_repo(tmp_path / "second", tests__test_a="import does_not_exist_anywhere\ndef test_x(): pass\n")
    r2 = run_tests(repo2, "full", timeout=60)
    assert r2["exit_code"] != 0 and any(p["outcome"] == "error" for p in r2["problems"])


def test_children_do_not_receive_secrets_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_API_TOKEN", "hunter2")
    monkeypatch.setenv("HARMLESS_SETTING", "visible")
    env = clean_env(str(tmp_path))
    assert "DEMO_API_TOKEN" not in env and env["HARMLESS_SETTING"] == "visible"
    repo = mini_repo(tmp_path, tests__test_env="import os\ndef test_no_secret():\n    assert 'DEMO_API_TOKEN' not in os.environ\n")
    assert run_tests(repo, "full", timeout=60)["counts"]["passed"] == 1


# ---------------------------------------------------------------------------------- diagnose ---
@pytest.mark.parametrize("text,category", [
    ("RuntimeError: mat1 and mat2 shapes cannot be multiplied (3x4 and 5x2)", "shape_mismatch"),
    ("ModuleNotFoundError: No module named 'foo'", "missing_dependency"),
    ("loss is nan after 3 steps", "non_finite"),
    ("_pickle.PicklingError: Can't pickle <function <lambda>>", "serialization"),
    ("TypeError: __init__() got an unexpected keyword argument 'lr'", "api_misuse"),
    ("the run timed out after 120s", "timeout"),
    ("ZeroDivisionError: float division by zero", "zero_division"),
    ("predicting twice on the same fitted model gives different results (hidden state changes during predict)", "hidden_state"),
    ("a loaded model predicts differently (max difference 0.0065)", "state_not_saved"),
    ("something nobody has seen before", "unknown"),
])
def test_diagnosis_rules_classify_known_failure_texts(text, category):
    d = dg.diagnose(text)
    assert d["category"] == category and d["hint"]


def test_an_external_explainer_is_labelled_unverified_and_cannot_break_the_run():
    ok = dg.explain({"text": "boom"}, lambda f: "try X")
    assert ok == {"status": "unverified suggestion", "text": "try X"}
    bad = dg.explain({"text": "boom"}, lambda f: 1 / 0)
    assert bad["status"] == "hook failed" and "ZeroDivisionError" in bad["text"]
    with pytest.raises(ValueError, match="package.module:function"):
        dg.load_hook("nocolon")


# ----------------------------------------------------------------------------------- verdict ---
def _tests(failed=0, exit_code=0, timed_out=False, passed=3):
    probs = [{"id": "t::x", "outcome": "failed", "message": "assert", "seconds": 0.1}] * failed
    return {"command": "pytest", "tier": "full", "exit_code": exit_code, "timed_out": timed_out, "seconds": 1.0,
            "counts": {"passed": passed, "failed": failed, "error": 0, "skipped": 0}, "problems": probs, "output_tail": ""}


def _static(level=None):
    return {"findings": [{"level": level, "check": "syntax", "path": "a.py", "message": "m"}] if level else [], "files_compiled": 3, "imports_checked": 4}


def _sim(status=None, ok=True):
    models = [{"model": "m", "family": "vector", "status": "covered", "scenarios": [{"name": "fit_predict", "status": status or "pass", "detail": "d", "seconds": 0.1}]}]
    return {"ok": ok, "error": None if ok else "boom", "version": "1", "added_by_plugins": []}, models


def test_verdict_is_verified_only_when_all_three_stages_ran_and_nothing_failed(tmp_path):
    reg, models = _sim()
    r = rp.build(str(tmp_path), _static(), _tests(), reg, models, ["x"], "full")
    assert r["verdict"]["status"] == "VERIFIED" and r["not_checked"]


def test_verdict_failed_for_each_kind_of_failure(tmp_path):
    reg, models = _sim()
    assert rp.build(str(tmp_path), _static("fail"), _tests(), reg, models, ["x"], "full")["verdict"]["status"] == "FAILED"
    assert rp.build(str(tmp_path), _static(), _tests(failed=1, exit_code=1), reg, models, ["x"], "full")["verdict"]["status"] == "FAILED"
    assert rp.build(str(tmp_path), _static(), _tests(timed_out=True, exit_code=None), reg, models, ["x"], "full")["verdict"]["status"] == "FAILED"
    reg2, models2 = _sim("fail")
    assert rp.build(str(tmp_path), _static(), _tests(), reg2, models2, ["x"], "full")["verdict"]["status"] == "FAILED"
    reg3, _ = _sim(ok=False)
    assert rp.build(str(tmp_path), _static(), _tests(), reg3, [], ["x"], "full")["verdict"]["status"] == "FAILED"


def test_verdict_incomplete_when_a_stage_did_not_run_and_warnings_do_not_fail(tmp_path):
    reg, models = _sim("warn")
    assert rp.build(str(tmp_path), _static(), None, reg, models, ["x"], "none")["verdict"]["status"] == "INCOMPLETE"
    full = rp.build(str(tmp_path), _static(), _tests(), reg, models, ["x"], "full")
    assert full["verdict"]["status"] == "VERIFIED" and any("not treated as a failure" in g for g in full["not_checked"])


def test_a_run_that_collected_no_tests_is_not_verified(tmp_path):
    reg, models = _sim()
    assert rp.build(str(tmp_path), _static(), _tests(passed=0, exit_code=5), reg, models, ["x"], "full")["verdict"]["status"] == "FAILED"


def test_quick_tier_and_missing_forbid_patterns_are_listed_as_not_verified(tmp_path):
    reg, models = _sim()
    gaps = " ".join(rp.build(str(tmp_path), _static(), _tests(), reg, models, [], "quick")["not_checked"])
    assert "slow were not run" in gaps and "forbidden-file patterns" in gaps


def test_report_round_trips_through_json_and_renders_markdown(tmp_path):
    reg, models = _sim("fail")
    r = rp.build(str(tmp_path), _static(), _tests(failed=1, exit_code=1), reg, models, ["x"], "full")
    paths = rp.save(r, str(tmp_path / "out"))
    assert json.load(open(paths["json"]))["verdict"] == r["verdict"]
    md = open(paths["md"]).read()
    assert "Verdict: FAILED" in md and "What was NOT verified" in md and "fit_predict" in md


# ------------------------------------------------------------------------------- simulation ---
PLUGIN = '''
import os, time
import torch, torch.nn as nn
from saturncube.base import BaseModel, register


class _Linear(nn.Module):
    def __init__(self, d_in, d_out, post=None):
        super().__init__()
        self.lin, self.post, self.calls = nn.Linear(d_in, d_out), post, 0

    def forward(self, x):
        self.calls += 1
        out = self.lin(x)
        return self.post(self, out) if self.post else out


@register("good_model", family="vector")
class GoodModel(BaseModel):
    """A plain linear model."""
    def build(self, d_in, d_out):
        return _Linear(d_in, d_out)


@register("nan_model", family="vector")
class NanModel(BaseModel):
    """Outputs NaN."""
    def build(self, d_in, d_out):
        return _Linear(d_in, d_out, lambda s, o: o * float("nan"))


@register("stateful_model", family="vector")
class StatefulModel(BaseModel):
    """Predictions drift with the number of calls."""
    def build(self, d_in, d_out):
        return _Linear(d_in, d_out, lambda s, o: o + 0.01 * s.calls)


@register("unsaved_state_model", family="vector")
class UnsavedStateModel(BaseModel):
    """Keeps state that is not a parameter (and not seeded), so a loaded copy differs."""
    def build(self, d_in, d_out):
        net = _Linear(d_in, d_out)
        net.extra = torch.arange(d_out).float() * (0.5 + 2.0 * int.from_bytes(os.urandom(2), "big") / 65536)   # per class, moderate, not a parameter, not seeded
        net.post = lambda s, o: o + s.extra
        return net


@register("nan_history_model", family="vector")
class NanHistoryModel(BaseModel):
    """Trains normally but records a NaN loss (the kind of reporting bug a NaN-masking error causes)."""
    def build(self, d_in, d_out):
        return _Linear(d_in, d_out)

    def fit(self, X, y, epochs=None, val_data=None):
        super().fit(X, y, epochs=epochs, val_data=val_data)
        self.history_["loss"].append(float("nan"))
        return self


@register("hanging_model", family="vector")
class HangingModel(BaseModel):
    """fit never returns."""
    def fit(self, X, y, epochs=None, val_data=None):
        while True:
            time.sleep(0.05)


@register("crashing_model", family="vector")
class CrashingModel(BaseModel):
    """fit kills the process."""
    def fit(self, X, y, epochs=None, val_data=None):
        os._exit(7)
'''


@pytest.fixture
def plugin_env(tmp_path, monkeypatch):
    write(tmp_path, "sentinel_demo_plugin.py", PLUGIN)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return ["sentinel_demo_plugin"]


def by_scenario(result):
    return {s["name"]: s for s in result["scenarios"]}


def test_good_model_passes_every_scenario_and_plugin_models_are_discovered(plugin_env):
    reg = list_models(ROOT, plugin_env)
    assert reg["ok"] and {"good_model", "nan_model"} <= set(reg["added_by_plugins"]) and "gru" not in reg["added_by_plugins"]
    r = simulate(ROOT, ["good_model"], plugin_env)[0]
    assert r["status"] == "covered" and all(s["status"] in ("pass", "warn") for s in r["scenarios"]), r
    assert by_scenario(r)["fit_predict"]["status"] == "pass" and by_scenario(r)["save_load"]["status"] == "pass"


def test_nan_outputs_are_caught(plugin_env):
    s = by_scenario(simulate(ROOT, ["nan_model"], plugin_env, ["fit_predict", "extreme_inputs"], confirm=False)[0])
    assert s["fit_predict"]["status"] == "fail" and "NaN" in s["fit_predict"]["detail"]


def test_hidden_state_between_predict_calls_is_caught(plugin_env):
    s = by_scenario(simulate(ROOT, ["stateful_model"], plugin_env, ["repeated_predict"], confirm=False)[0])
    assert s["repeated_predict"]["status"] == "fail" and "hidden state" in s["repeated_predict"]["detail"]


def test_state_that_is_not_saved_is_caught_by_the_round_trip(plugin_env):
    s = by_scenario(simulate(ROOT, ["unsaved_state_model"], plugin_env, ["save_load"], confirm=False)[0])
    assert s["save_load"]["status"] == "fail" and "differently" in s["save_load"]["detail"]


def test_a_hanging_model_is_killed_and_the_run_continues(plugin_env):
    # the stall must outlast the worker's start-up and the ordinary run of a small model on a slow machine
    res = simulate(ROOT, ["hanging_model", "good_model"], plugin_env, ["fit_predict"], stall=30, confirm=False)
    by = {r["model"]: r for r in res}
    assert "killed after 30s" in by["hanging_model"]["scenarios"][0]["detail"]
    assert by["good_model"]["scenarios"][0]["status"] == "pass"


def test_a_crashing_model_is_recorded_and_the_run_continues(plugin_env):
    res = simulate(ROOT, ["crashing_model", "good_model"], plugin_env, ["fit_predict"], stall=30, confirm=False)
    by = {r["model"]: r for r in res}
    assert "died" in by["crashing_model"]["scenarios"][0]["detail"] and "7" in by["crashing_model"]["scenarios"][0]["detail"]
    assert by["good_model"]["scenarios"][0]["status"] == "pass"


def test_failures_are_confirmed_by_rerunning_them_alone(plugin_env):
    r = simulate(ROOT, ["stateful_model"], plugin_env, ["repeated_predict"], confirm=True)[0]
    assert by_scenario(r)["repeated_predict"]["reproduced"] is True


def test_models_without_a_generic_profile_are_reported_as_not_simulated(plugin_env):
    by = {r["model"]: r for r in simulate(ROOT, ["dqn", "gcn", "orchestra_does_not_exist"][:2], plugin_env, ["fit_predict"], confirm=False)}
    assert by["dqn"]["status"] == "skipped" and "not a BaseModel" in by["dqn"]["reason"]
    assert by["gcn"]["status"] == "skipped" and "graph" in by["gcn"]["reason"]


# ------------------------------------------------------------------------ independence, regress ---
def test_a_library_that_cannot_be_imported_is_a_finding_not_a_crash(tmp_path):
    repo = mini_repo(tmp_path, saturncube__INIT='raise ImportError("boom: the registry is broken")\n',
                     tests__test_a="def test_ok():\n    assert True\n")
    reg = list_models(repo)
    assert not reg["ok"] and "boom" in reg["error"]
    lines = []
    code = cli.main(["check", "--repo", repo, "--tier", "full", "--out", str(tmp_path / "out"), "--forbid", "none/*"], log=lines.append)
    assert code == 1
    latest = json.load(open(tmp_path / "out" / "latest.json"))
    assert latest["verdict"]["status"] == "FAILED" and latest["tests"]["counts"]["passed"] == 1 and latest["static"] is not None
    assert any(d["where"] == "registry" and d["category"] == "missing_dependency" for d in latest["diagnoses"])


def test_regression_tests_are_written_for_reproduced_failures_and_fail_until_fixed(plugin_env, tmp_path, monkeypatch):
    res = simulate(ROOT, ["stateful_model", "good_model"], plugin_env, ["repeated_predict"], confirm=True)
    report = rp.build(ROOT, None, None, {"ok": True, "version": "x", "added_by_plugins": []}, res, (), None, plugin_env)
    written = regress.write_regressions(report, str(tmp_path / "regressions"))
    assert [os.path.basename(w) for w in written] == ["test_sentinel_stateful_model_repeated_predict.py"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.environ["PYTHONPATH"], ROOT]))
    r = subprocess.run([sys.executable, "-m", "pytest", written[0], "-q", "-p", "no:cacheprovider"], env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert r.returncode == 1 and "hidden state" in r.stdout


def test_command_line_check_on_the_real_repository_for_one_model(tmp_path):
    lines = []
    code = cli.main(["check", "--repo", ROOT, "--tier", "full", "--model", "gru", "--out", str(tmp_path), "--pytest-args", "tests/test_errors.py"], log=lines.append)
    latest = json.load(open(tmp_path / "latest.json"))
    assert code == 0 and latest["verdict"]["status"] == "VERIFIED", latest["verdict"]
    assert latest["simulation"]["covered"] == 1 and latest["tests"]["counts"]["failed"] == 0


def test_investigate_reads_the_latest_report_and_regress_needs_one(tmp_path):
    lines = []
    assert cli.main(["investigate", "--repo", str(tmp_path)], log=lines.append) == 2 and "run `check`" in lines[0]
    reg, models = _sim("fail")
    r = rp.build(str(tmp_path), _static("fail"), _tests(), reg, models, ["x"], "full")
    rp.save(r, str(tmp_path / ".sentinel"))
    lines.clear()
    assert cli.main(["investigate", "--repo", str(tmp_path), "--explain-with", "json:dumps"], log=lines.append) == 0
    text = "\n".join(lines)
    assert "category" in text and "unverified suggestion" in text


# ------------------------------------------------------------------------ requested stages ---
def test_a_run_of_only_the_requested_stages_passes_but_is_not_called_verified(tmp_path):
    reg, models = _sim()
    r = rp.build(str(tmp_path), None, None, reg, models, (), None, (), ["simulation"])
    assert r["verdict"]["status"] == "PASSED" and "not a full verification" in r["verdict"]["because"][0]
    only_static = rp.build(str(tmp_path), _static(), None, None, None, (), None, (), ["static"])
    assert only_static["verdict"]["status"] == "PASSED"


def test_a_requested_stage_that_did_not_run_is_incomplete_and_failures_still_fail(tmp_path):
    reg, models = _sim()
    r = rp.build(str(tmp_path), None, None, reg, models, (), None, (), ["tests", "simulation"])
    assert r["verdict"]["status"] == "INCOMPLETE" and "tests" in r["verdict"]["because"][0]
    reg2, models2 = _sim("fail")
    assert rp.build(str(tmp_path), None, None, reg2, models2, (), None, (), ["simulation"])["verdict"]["status"] == "FAILED"


def test_the_report_does_not_mention_zero_skipped_models_and_pluralises_warnings(tmp_path):
    reg, models = _sim("warn")
    gaps = rp.build(str(tmp_path), None, None, reg, models, (), None, (), ["simulation"])["not_checked"]
    assert not any("not simulated" in g for g in gaps)
    assert any("1 simulation warning was not treated" in g for g in gaps)


def test_command_line_exit_codes_for_partial_runs(tmp_path):
    lines = []
    assert cli.main(["simulate", "--repo", ROOT, "--model", "gru", "--out", str(tmp_path / "a")], log=lines.append) == 0
    assert json.load(open(tmp_path / "a" / "latest.json"))["verdict"]["status"] == "PASSED"
    repo = mini_repo(tmp_path / "proj", demo__core="import numpy as np\n")
    assert cli.main(["check", "--repo", repo, "--tier", "none", "--no-simulate", "--forbid", "none/*", "--out", str(tmp_path / "b")], log=lines.append) == 0
    assert json.load(open(tmp_path / "b" / "latest.json"))["verdict"]["status"] == "PASSED"
    assert cli.main(["check", "--repo", repo, "--tier", "none", "--forbid", "none/*", "--out", str(tmp_path / "c")], log=lines.append) in (0, 1)   # simulation requested


# ------------------------------------------------------------------------------ portability ---
def _portability(repo, strict):
    return [(f["level"], f["path"].replace(os.sep, "/"), f["message"]) for f in run_static(repo, (), strict)["findings"] if f["check"] == "portability"]


def test_an_unguarded_posix_only_import_fails_in_portable_mode_and_warns_otherwise(tmp_path):
    repo = mini_repo(tmp_path, demo__a="import resource\n", demo__b="try:\n    import resource\nexcept ImportError:\n    resource = None\n",
                     demo__c="def f():\n    import fcntl\n")
    strict = _portability(repo, True)
    assert ("fail", "demo/a.py") in [(l, p) for l, p, _ in strict]
    assert not any(p == "demo/b.py" for _, p, _ in strict)                       # guarded: fine
    assert ("warn", "demo/c.py") in [(l, p) for l, p, _ in strict]               # inside a function: only a warning
    assert ("warn", "demo/a.py") in [(l, p) for l, p, _ in _portability(repo, False)]


def test_posix_only_attributes_warn_unless_the_file_tests_for_them(tmp_path):
    repo = mini_repo(tmp_path,
                     demo__a="import os, signal\ndef f(p):\n    os.killpg(p, signal.SIGKILL)\n",
                     demo__b="import os, signal\nok = hasattr(os, 'killpg') and hasattr(signal, 'SIGKILL')\ndef f(p):\n    if ok:\n        os.killpg(p, signal.SIGKILL)\n")
    found = _portability(repo, True)
    messages = [m for _, p, m in found if p == "demo/a.py"]
    assert any("os.killpg" in m for m in messages) and any("signal.SIGKILL" in m for m in messages)
    assert not any(p == "demo/b.py" for _, p, _ in found)


def test_the_portable_setting_in_sentinel_json_turns_the_warning_into_a_failure(tmp_path):
    repo = mini_repo(tmp_path, demo__a="import resource\n", tests__test_x="def test_ok():\n    assert True\n")
    write(repo, "sentinel.json", '{"portable": true}')
    lines = []
    cli.main(["check", "--repo", repo, "--tier", "none", "--no-simulate", "--forbid", "none/*", "--out", str(tmp_path / "o")], log=lines.append)
    assert json.load(open(tmp_path / "o" / "latest.json"))["verdict"]["status"] == "FAILED"


def test_a_non_finite_recorded_loss_is_caught_even_though_training_worked(plugin_env):
    bad = by_scenario(simulate(ROOT, ["nan_history_model"], plugin_env, ["training_diagnostics"], confirm=False)[0])
    assert bad["training_diagnostics"]["status"] == "fail" and "NaN or infinity at epoch" in bad["training_diagnostics"]["detail"]
    good = by_scenario(simulate(ROOT, ["good_model"], plugin_env, ["training_diagnostics"], confirm=False)[0])
    assert good["training_diagnostics"]["status"] == "pass"
