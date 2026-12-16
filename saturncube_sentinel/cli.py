"""Command line: saturncube-sentinel check | simulate | inspect | investigate | regress."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, regress as _regress, report as _report
from .diagnose import explain, load_hook
from .runner import run_tests
from .simulate import list_models, simulate
from .static import run_static

DEFAULT_FORBID = ["tests/test_wheels_*.py", "examples/c_pipeline.py"]  # stale files this project once shipped by accident


def _common(p):
    p.add_argument("--repo", default=".", help="repository root (default: current directory)")
    p.add_argument("--out", default=None, help="where reports go (default: <repo>/.sentinel)")
    p.add_argument("--plugin", action="append", default=[], help="a module to import before listing models (a contributed architecture); repeatable")
    p.add_argument("--python", default=None, help="interpreter for child processes (default: the one running Sentinel)")


def _select(registry, args):
    models = registry["models"]
    if getattr(args, "plugin_only", False):
        models = [m for m in models if m["name"] in set(registry.get("added_by_plugins", []))]
    if getattr(args, "family", None):
        models = [m for m in models if m["family"] == args.family]
    if getattr(args, "model", None):
        models = [m for m in models if m["name"] in args.model]
    return [m["name"] for m in models]


def load_config(repo):
    """sentinel.json in the repo root: {"model_args": {name: {...}}, "forbid": [globs]}. Returns (dict, path or None)."""
    path = os.path.join(repo, "sentinel.json")
    if os.path.isfile(path):
        return json.load(open(path, encoding="utf-8")), path
    return {}, None


def _simulation(args, log):
    registry = list_models(args.repo, args.plugin, args.python)
    if not registry["ok"]:
        log("registry could not be read: %s" % registry["error"])
        return registry, []
    names = _select(registry, args)
    log("simulating %d models" % len(names))
    return registry, simulate(args.repo, names, args.plugin, None, args.python, args.stall, log=log, config=load_config(args.repo)[1])


def _finish(report, args, log):
    paths = _report.save(report, args.out or os.path.join(args.repo, ".sentinel"))
    log("")
    log(_report.to_markdown(report))
    log("report: %s" % paths["md"])
    return {"VERIFIED": 0, "PASSED": 0, "FAILED": 1}.get(report["verdict"]["status"], 2)


def cmd_check(args, log):
    forbid = args.forbid if args.forbid is not None else load_config(args.repo)[0].get("forbid", DEFAULT_FORBID)
    static = run_static(args.repo, forbid, load_config(args.repo)[0].get("portable", False))
    tests = run_tests(args.repo, args.tier, args.pytest_args, args.test_timeout, args.python) if args.tier != "none" else None
    registry, models = (None, None)
    if not args.no_simulate:
        registry, models = _simulation(args, log)
    requested = ["static"] + (["tests"] if args.tier != "none" else []) + ([] if args.no_simulate else ["simulation"])
    return _finish(_report.build(args.repo, static, tests, registry, models, forbid, args.tier, args.plugin, requested), args, log)


def cmd_simulate(args, log):
    registry, models = _simulation(args, log)
    return _finish(_report.build(args.repo, None, None, registry, models, (), None, args.plugin, ["simulation"]), args, log)


def cmd_inspect(args, log):
    if os.path.isdir(args.target):
        static = run_static(args.target, args.forbid or [], load_config(args.target)[0].get("portable", False))
        return _finish(_report.build(args.target, static, None, None, None, args.forbid or [], None, (), ["static"]), argparse.Namespace(out=args.out, repo=args.target), log)
    args.model = [args.target]
    registry, models = _simulation(args, log)
    return _finish(_report.build(args.repo, None, None, registry, models, (), None, args.plugin, ["simulation"]), args, log)


def cmd_investigate(args, log):
    path = os.path.join(args.out or os.path.join(args.repo, ".sentinel"), "latest.json")
    if not os.path.isfile(path):
        log("no report at %s: run `check` or `simulate` first" % path)
        return 2
    report = json.load(open(path, encoding="utf-8"))
    log("latest report: %s, verdict %s" % (report["created"], report["verdict"]["status"]))
    hook = load_hook(args.explain_with) if args.explain_with else None
    if not report["diagnoses"]:
        log("no failures to investigate")
    for d in report["diagnoses"]:
        log("\n%s\n  category: %s\n  hint: %s\n  evidence: %s" % (d["where"], d["category"], d["hint"], d["text"].strip().replace("\n", "\n    ")[:500]))
        if hook:
            e = explain(d, hook)
            log("  [%s] %s" % (e["status"], e["text"]))
    return 0


def cmd_regress(args, log):
    path = os.path.join(args.out or os.path.join(args.repo, ".sentinel"), "latest.json")
    if not os.path.isfile(path):
        log("no report at %s" % path)
        return 2
    written = _regress.write_regressions(json.load(open(path, encoding="utf-8")), os.path.join(args.repo, args.outdir))
    log("wrote %d regression tests" % len(written))
    for w in written:
        log("  " + w)
    return 0


def main(argv=None, log=print):
    ap = argparse.ArgumentParser(prog="saturncube-sentinel", description="Verify a library by executing it and collecting evidence. Not a sandbox.")
    ap.add_argument("--version", action="version", version="Sentinel " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="static checks, the test suite and the simulations")
    _common(c)
    c.add_argument("--tier", choices=["quick", "full", "none"], default="quick")
    c.add_argument("--pytest-args", nargs=argparse.REMAINDER, default=[])
    c.add_argument("--forbid", action="append", default=None, help="a glob of files that must not exist (default: this project's known stale files)")
    c.add_argument("--no-simulate", action="store_true")
    for p in (c,):
        p.add_argument("--test-timeout", type=int, default=900)
    s = sub.add_parser("simulate", help="only the simulations")
    _common(s)
    for p in (c, s):
        p.add_argument("--family", default=None)
        p.add_argument("--model", action="append", default=None)
        p.add_argument("--plugin-only", action="store_true", help="simulate only the models that --plugin modules registered")
        p.add_argument("--stall", type=int, default=120, help="seconds without progress before a worker is killed")
    i = sub.add_parser("inspect", help="one registered model, or the static checks of a directory")
    _common(i)
    i.add_argument("target")
    i.add_argument("--forbid", action="append", default=None)
    i.add_argument("--stall", type=int, default=120)
    v = sub.add_parser("investigate", help="read the latest report and classify its failures (--explain-with plugs in an external explainer)")
    _common(v)
    v.add_argument("--latest-failure", action="store_true")
    v.add_argument("--explain-with", default=None, help="package.module:function; its output is shown as an unverified suggestion")
    r = sub.add_parser("regress", help="write regression tests for the failures that reproduced")
    _common(r)
    r.add_argument("--outdir", default="tests/regressions")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "simulate": cmd_simulate, "inspect": cmd_inspect, "investigate": cmd_investigate, "regress": cmd_regress}[args.cmd](args, log)


if __name__ == "__main__":
    sys.exit(main())
