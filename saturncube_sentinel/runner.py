"""Run a repository's own test suite in a subprocess and read the result from the JUnit XML it writes."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

SECRET_WORDS = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL|PRIVATE_?KEY|AUTH|^AWS_|^GITHUB_|^GH_|^NPM_|^PYPI_|^TWINE_", re.I)
TIERS = {"quick": ["-m", "not slow"], "full": [], "none": None}


def clean_env(repo, extra=None):
    """The environment for a child process: secrets removed, the repo and Sentinel itself importable. NOT a sandbox."""
    env = {k: v for k, v in os.environ.items() if not SECRET_WORDS.search(k)}
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([p for p in (os.path.abspath(repo), here, env.get("PYTHONPATH", "")) if p])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


def _limits(max_memory_mb):
    if not max_memory_mb:
        return None
    try:
        import resource
    except ImportError:  # Windows
        return None

    def apply():
        limit = int(max_memory_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return apply


def parse_junit(path, limit=3000):
    """-> (counts, problems) where problems lists every failed, errored or skipped test with its message."""
    root = ET.parse(path).getroot()
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    problems = []
    for case in root.iter("testcase"):
        node, outcome = None, "passed"
        for tag, name in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            node = case.find(tag)
            if node is not None:
                outcome = name
                break
        counts[outcome] += 1
        if outcome != "passed":
            text = ((node.get("message") or "") + "\n" + (node.text or "")).strip()
            problems.append({"id": "%s::%s" % (case.get("classname", ""), case.get("name", "")), "outcome": outcome, "message": text[-limit:],
                             "seconds": float(case.get("time") or 0)})
    return counts, problems


def run_tests(repo, tier="quick", pytest_args=(), timeout=900, python=None, max_memory_mb=None):
    """Run pytest in `repo`. Returns a dict with the command, exit code, counts, problems and what was (not) run."""
    python = python or sys.executable
    args = TIERS.get(tier, None)
    if args is None and tier != "full":
        raise ValueError("tier must be quick, full or none")
    with tempfile.TemporaryDirectory(prefix="sentinel_") as tmp:
        xml = os.path.join(tmp, "junit.xml")
        cmd = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=" + xml] + list(args) + list(pytest_args)
        t0, timed_out = time.time(), False
        try:
            proc = subprocess.run(cmd, cwd=repo, env=clean_env(repo), capture_output=True, text=True, timeout=timeout, preexec_fn=_limits(max_memory_mb))
            code, out = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        except subprocess.TimeoutExpired as e:
            timed_out, code = True, None
            out = ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) if e.stdout else ""
        result = {"command": " ".join(cmd), "tier": tier, "exit_code": code, "timed_out": timed_out,
                  "seconds": round(time.time() - t0, 1), "output_tail": out[-1500:]}
        if os.path.isfile(xml):
            try:
                result["counts"], result["problems"] = parse_junit(xml)
            except ET.ParseError:
                result["counts"], result["problems"] = None, []
        else:
            result["counts"], result["problems"] = None, []
    if result["counts"] is None:
        why = "timed out after %ds" % timeout if timed_out else "pytest did not write a result file (collection error, crash or no tests): exit code %s" % code
        result["problems"] = [{"id": "<pytest run>", "outcome": "error", "message": (why + "\n" + result["output_tail"])[-3000:], "seconds": 0.0}]
    return result
