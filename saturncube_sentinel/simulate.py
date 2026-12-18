"""Run the simulation scenarios in worker processes and collect the results (this module never imports the library)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

from .runner import clean_env
from .scenarios import SCENARIO_NAMES  # noqa: F401  (names only; importing scenarios does not import the library)


def _read(path):
    if not os.path.isfile(path):
        return []
    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass  # a line cut off by a kill
    return events


def _spawn(repo, args, progress, python, env):
    cmd = [python, "-m", "saturncube_sentinel._worker", "--progress", progress] + args
    return subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _run_worker(repo, args, progress, python, env, stall, total=None):
    """Run a worker until it exits or makes no progress for `stall` seconds. Returns (events, exit_code, killed, output)."""
    proc = _spawn(repo, args, progress, python, env)
    last_size, last_change, killed, t0, started = 0, time.time(), False, time.time(), False
    while proc.poll() is None:
        time.sleep(0.2)
        size = os.path.getsize(progress) if os.path.isfile(progress) else 0
        if size > last_size:  # a real event was appended (the empty file the worker opens is not progress)
            last_size, last_change, started = size, time.time(), True
        idle = time.time() - last_change
        # Before the worker's first event, importing torch and the library is a fixed cost, not a stall: allow it
        # a startup budget. After that, `stall` seconds without progress really means the model is stuck.
        if (idle > stall if started else time.time() - t0 > max(stall, 120)) or (total and time.time() - t0 > total):
            proc.kill()
            killed = True
            break
    try:
        output = proc.communicate(timeout=10)[0] or ""
    except subprocess.TimeoutExpired:
        proc.kill()
        output = ""
    return _read(progress), proc.returncode, killed, output[-1500:]


def list_models(repo, plugins=(), python=None, timeout=120):
    """Ask a worker for the registry. Returns {'ok', 'models', 'version', 'added_by_plugins', 'error'}."""
    python = python or sys.executable
    env = clean_env(repo)
    with tempfile.TemporaryDirectory(prefix="sentinel_") as tmp:
        progress = os.path.join(tmp, "list.jsonl")
        args = ["--list"] + [x for p in plugins for x in ("--plugin", p)]
        events, code, killed, output = _run_worker(repo, args, progress, python, env, timeout)
    for ev in events:
        if ev["event"] == "registry":
            return {"ok": True, "models": ev["models"], "version": ev.get("version"), "added_by_plugins": ev.get("added_by_plugins", [])}
        if ev["event"] == "registry_error":
            return {"ok": False, "error": ev["error"], "trace": ev.get("trace", ""), "models": []}
    return {"ok": False, "error": "the worker produced no registry (exit code %s%s)" % (code, ", killed after a stall" if killed else ""), "trace": output, "models": []}


def simulate(repo, models, plugins=(), scenarios=None, python=None, stall=120, confirm=True, log=None, config=None):
    """Run scenarios on `models` (a list of names). A model that hangs is killed and the run resumes after it.
    Returns a list of per-model result dicts. Failing scenarios are re-run once alone in a fresh worker: `reproduced`."""
    python = python or sys.executable
    env = clean_env(repo)
    results, remaining = {}, list(models)
    extra = ([x for p in plugins for x in ("--plugin", p)] + (["--scenarios", ",".join(scenarios)] if scenarios else [])
             + (["--config", config] if config else []))
    with tempfile.TemporaryDirectory(prefix="sentinel_") as tmp:
        attempt = 0
        while remaining:
            attempt += 1
            progress = os.path.join(tmp, "run%d.jsonl" % attempt)
            events, code, killed, output = _run_worker(repo, extra + ["--models", ",".join(remaining)], progress, python, env, stall)
            current = None
            for ev in events:
                if ev["event"] == "start":
                    current = ev["model"]
                elif ev["event"] == "result":
                    results[ev["model"]] = ev["result"]
                    current = None
                    if log:
                        log("  %-26s %s" % (ev["model"], ev["result"]["status"]))
                elif ev["event"] == "registry_error":
                    for m in remaining:
                        results.setdefault(m, {"model": m, "family": None, "status": "covered", "scenarios": [
                            {"name": "import", "status": "fail", "detail": ev["error"], "trace": ev.get("trace", ""), "seconds": 0.0}]})
                    remaining = []
                    break
            if not remaining:
                break
            done = [m for m in remaining if m in results]
            if current and current not in results:  # died or hung while running `current`
                why = "killed after %ds without progress" % stall if killed else "the worker process died (exit code %s)" % code
                results[current] = {"model": current, "family": None, "status": "covered", "scenarios": [
                    {"name": "worker", "status": "fail", "detail": why, "trace": output, "seconds": float(stall) if killed else 0.0}]}
                done.append(current)
                if log:
                    log("  %-26s worker problem: %s" % (current, why))
            remaining = [m for m in remaining if m not in results]
            if not done and remaining:  # nothing finished and nothing identified: stop instead of looping
                for m in remaining:
                    results[m] = {"model": m, "family": None, "status": "covered", "scenarios": [
                        {"name": "worker", "status": "fail", "detail": "the worker made no progress (exit code %s)" % code, "trace": output, "seconds": 0.0}]}
                remaining = []
    ordered = [results[m] for m in models if m in results]
    if confirm:
        for r in ordered:
            for s in r.get("scenarios", []):
                if s["status"] == "fail" and s["name"] not in ("construct", "import", "worker"):
                    again = simulate(repo, [r["model"]], plugins, [s["name"]], python, stall, confirm=False, config=config)
                    s["reproduced"] = bool(again and again[0]["scenarios"] and again[0]["scenarios"][0]["status"] == "fail")
    return ordered
