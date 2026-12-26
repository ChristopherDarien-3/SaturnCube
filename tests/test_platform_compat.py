"""Windows portability. These tests EMULATE a platform without POSIX features (they block the `resource` module and remove
os.killpg and os.setsid in a subprocess); they are not a run on Windows. The experimental platforms.yml workflow runs
the suite on a real Windows runner."""
import os
import subprocess
import sys
import textwrap
import warnings

import pytest

import saturncube as sc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NO_POSIX = textwrap.dedent("""
    import os, signal, sys, warnings
    sys.modules["resource"] = None                      # `import resource` now raises ImportError, as on Windows
    for name in ("killpg", "setsid"):                   # (signal.SIGKILL is left alone: the standard library's Popen.kill uses it on POSIX)
        if hasattr(os, name):
            delattr(os, name)

    import saturncube as sc                             # must not raise
    print("import ok", sc.__version__)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sandbox = sc.PythonSandbox(timeout=1.5)
    assert any(issubclass(w.category, RuntimeWarning) and "cannot enforce" in str(w.message) for w in caught), caught
    assert sandbox.limits_enforced == {"wall_clock": True, "cpu_seconds": False, "memory": False, "output_size": False}, sandbox.limits_enforced
    ok = sandbox.run("print(6 * 7)")
    assert ok.stdout.strip() == "42" and not ok.timed_out, ok
    hung = sandbox.run("while True:\\n    pass")
    assert hung.timed_out, hung
    try:
        sc.PythonSandbox(strict=True)
        raise SystemExit("strict=True should have raised")
    except RuntimeError as e:
        assert "cannot enforce" in str(e)
    cases = sandbox.call_cases("def f(x):\\n    return x + 1", "f", [((1,), 2), ((5,), 6)])
    assert cases == [("ok", 2), ("ok", 6)], cases
    print("sandbox ok")
""")


def run_script(code, timeout=120):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=timeout)


def test_the_package_imports_and_the_sandbox_degrades_honestly_without_posix_features():
    r = run_script(NO_POSIX)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "import ok" in r.stdout and "sandbox ok" in r.stdout


def test_on_a_posix_system_the_sandbox_enforces_every_limit_and_does_not_warn():
    if sc.pycode.resource is None:
        pytest.skip("no resource module on this platform")
    if sys.platform == "darwin":
        pytest.skip("macOS cannot set the memory limit; tested separately below")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sandbox = sc.PythonSandbox()
    assert all(sandbox.limits_enforced.values())


def test_non_ascii_source_survives_the_sandbox():
    sandbox = sc.PythonSandbox(timeout=5.0)
    result = sandbox.run("print('caf\u00e9 \u03c0 \u20ac')")
    assert result.stdout.strip() == "caf\u00e9 \u03c0 \u20ac"


def test_the_library_has_no_unguarded_posix_only_imports():
    from saturncube_sentinel.static import check_portability
    found = [f for f in check_portability(ROOT, strict=True) if f["level"] == "fail"]
    assert found == [], found


def test_a_data_spec_with_non_ascii_class_names_round_trips(tmp_path):
    import numpy as np
    X = np.random.default_rng(0).normal(size=(12, 2)).astype("float32")
    y = np.array(["caf\u00e9", "na\u00efve", "\u03c0"] * 4)
    m = sc.MLP(epochs=2, seed=0).fit(X, y)
    path = str(tmp_path / "m.pt")
    m.save(path)
    assert sorted(sc.MLP.load(path).classes_) == sorted(set(y))


def test_non_ascii_source_survives_a_narrow_default_text_encoding():
    """Emulates a platform whose default text encoding cannot represent these characters (Windows uses cp1252)."""
    code = ("import saturncube as sc\n"
            "r = sc.PythonSandbox(timeout=10.0).run(\"print('\\\\u03c0 \\\\u20ac')\\nx = '\\u03c0'\\n\")\n"
            "assert r.returncode == 0, r.stderr\n"
            "print('narrow ok')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]),
               PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C", LANG="C")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and "narrow ok" in r.stdout, r.stderr[-800:]


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX resource limits")
def test_sandbox_skips_the_memory_limit_on_macos_and_says_so(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.warns(RuntimeWarning, match="memory limit"):
        sandbox = sc.PythonSandbox()
    assert not sandbox.limits_enforced["memory"] and sandbox.limits_enforced["cpu_seconds"]
    with pytest.raises(RuntimeError, match="memory limit"):
        sc.PythonSandbox(strict=True)
    monkeypatch.setattr("resource.RLIMIT_AS", -1)  # setting it would now fail, as it does on macOS
    assert sandbox.run("print(6 * 7)").stdout == "42\n"
