"""Assemble the verification report and say what was and was not verified."""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import sys

from . import __version__
from .diagnose import diagnose


def _simulation_failures(sim):
    for r in sim.get("models", []):
        for s in r.get("scenarios", []):
            if s["status"] in ("fail", "warn"):
                yield r, s


ALL_STAGES = ("static", "tests", "simulation")


def build(repo, static=None, tests=None, registry=None, models=None, forbid=(), tier=None, plugins=(), requested=None):
    """Collect the stages that ran into one report dict. A stage that did not run is None and is listed in not_checked.
    `requested` names the stages the user asked for (default: all three); the verdict is VERIFIED only if all three ran."""
    report = {"sentinel_version": __version__, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
              "repo": os.path.abspath(repo), "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
              "requested": list(requested or ALL_STAGES), "static": static, "tests": tests, "simulation": None}
    if registry is not None:
        report["environment"]["library_version"] = registry.get("version")
        covered = [m for m in (models or []) if m["status"] == "covered"]
        skipped = [m for m in (models or []) if m["status"] == "skipped"]
        report["simulation"] = {"registry_ok": registry["ok"], "registry_error": registry.get("error"), "registry_trace": registry.get("trace"),
                                "models": models or [], "covered": len(covered), "skipped": len(skipped),
                                "plugins": list(plugins), "added_by_plugins": registry.get("added_by_plugins", [])}
    diagnoses = []
    if static:
        for f in static["findings"]:
            if f["level"] == "fail":
                diagnoses.append({"where": "static/%s %s" % (f["check"], f["path"]), "text": f["message"], **diagnose(f["message"])})
    if tests:
        for p in tests["problems"]:
            if p["outcome"] in ("failed", "error"):
                diagnoses.append({"where": "test " + p["id"], "text": p["message"][-600:], **diagnose(p["message"])})
    if report["simulation"]:
        sim = report["simulation"]
        if not sim["registry_ok"]:
            diagnoses.append({"where": "registry", "text": sim["registry_error"] or "", **diagnose((sim["registry_error"] or "") + (sim.get("registry_trace") or ""))})
        for r, s in _simulation_failures(sim):
            if s["status"] == "fail":
                diagnoses.append({"where": "simulate %s/%s" % (r["model"], s["name"]), "text": (s["detail"] + "\n" + s.get("trace", ""))[-600:],
                                  **diagnose(s["detail"] + " " + s.get("trace", ""))})
    report["diagnoses"] = diagnoses
    report["not_checked"] = not_checked(report, tier, forbid)
    report["verdict"] = verdict(report)
    return report


def not_checked(report, tier, forbid):
    gaps = []
    if report["static"] is None:
        gaps.append("static checks did not run")
    if report["tests"] is None:
        gaps.append("the test suite did not run")
    elif tier == "quick":
        gaps.append("tests marked slow were not run (tier quick)")
    elif report["tests"]["counts"] and report["tests"]["counts"]["skipped"]:
        gaps.append("%d tests were skipped by the suite itself" % report["tests"]["counts"]["skipped"])
    if report["static"] is not None and not forbid:
        gaps.append("no forbidden-file patterns were given, so stale files were not checked for")
    sim = report["simulation"]
    if sim is None:
        gaps.append("simulation did not run")
    elif sim["registry_ok"]:
        if sim["skipped"]:
            gaps.append("%d registry entries were not simulated (no generic scenario applies; reasons per model in the report)" % sim["skipped"])
        warns = sum(1 for _ in _simulation_failures(sim) if _[1]["status"] == "warn")
        if warns:
            gaps.append("%d simulation warning was not treated as a failure" % warns if warns == 1 else "%d simulation warnings were not treated as failures" % warns)
    gaps.append("only the Python and platform in 'environment' were tried (other Python versions, GPU and other operating systems were not)")
    gaps.append("scenarios use tiny synthetic data: they show that a model runs and behaves sensibly, not that it learns well")
    return gaps


def verdict(report):
    fails = []
    if report["static"] and any(f["level"] == "fail" for f in report["static"]["findings"]):
        fails.append("static")
    t = report["tests"]
    if t and (t["timed_out"] or t["exit_code"] not in (0, 5) or any(p["outcome"] in ("failed", "error") for p in t["problems"])):
        fails.append("tests")
    if t and t["counts"] is not None and sum(t["counts"].values()) == 0:
        fails.append("tests (none collected)")
    sim = report["simulation"]
    if sim and (not sim["registry_ok"] or any(s["status"] == "fail" for _, s in _simulation_failures(sim))):
        fails.append("simulation")
    if fails:
        return {"status": "FAILED", "because": fails}
    requested = report.get("requested") or list(ALL_STAGES)
    ran = {name for name, v in (("static", report["static"]), ("tests", t), ("simulation", sim)) if v is not None}
    missing = [s for s in requested if s not in ran]
    if missing:
        return {"status": "INCOMPLETE", "because": ["requested but not run: " + ", ".join(sorted(missing))]}
    if set(requested) != set(ALL_STAGES):
        return {"status": "PASSED", "because": ["nothing failed in the stages you asked for: %s. This is not a full verification" % ", ".join(requested)]}
    return {"status": "VERIFIED", "because": ["nothing failed in the stages that ran; see not_checked for what that does not cover"]}


def to_markdown(report):
    v = report["verdict"]
    L = ["# Sentinel verification report", "", "**Verdict: %s** (%s)" % (v["status"], "; ".join(v["because"])), "",
         "- repository: `%s`" % report["repo"], "- created: %s, Sentinel %s" % (report["created"], report["sentinel_version"]),
         "- environment: Python %s, %s%s" % (report["environment"]["python"], report["environment"]["platform"],
                                          ", library %s" % report["environment"]["library_version"] if report["environment"].get("library_version") else ""), ""]
    st = report["static"]
    if st:
        fails = [f for f in st["findings"] if f["level"] == "fail"]
        warns = [f for f in st["findings"] if f["level"] == "warn"]
        L += ["## Static checks", "", "%d files compiled, %d imports checked: %d failures, %d warnings." % (st["files_compiled"], st["imports_checked"], len(fails), len(warns)), ""]
        L += ["- **%s** `%s` %s: %s" % (f["level"].upper(), f["check"], f["path"], f["message"]) for f in fails + warns]
        L.append("")
    t = report["tests"]
    if t:
        c = t["counts"]
        L += ["## Tests (%s tier)" % t["tier"], "", "`%s`" % t["command"], "",
              ("%d passed, %d failed, %d errors, %d skipped in %.0f s (exit code %s)" % (c["passed"], c["failed"], c["error"], c["skipped"], t["seconds"], t["exit_code"]))
              if c else "no result file; exit code %s%s" % (t["exit_code"], ", timed out" if t["timed_out"] else ""), ""]
        for p in t["problems"][:25]:
            if p["outcome"] in ("failed", "error"):
                L += ["- **%s** `%s`" % (p["outcome"].upper(), p["id"]), "  ```", "  " + p["message"][-500:].replace("\n", "\n  "), "  ```"]
        L.append("")
    sim = report["simulation"]
    if sim:
        L += ["## Simulation", ""]
        if not sim["registry_ok"]:
            L += ["**The library could not be imported or its registry could not be read:** `%s`" % sim["registry_error"], ""]
        else:
            L += ["%d models simulated, %d not simulated." % (sim["covered"], sim["skipped"]), ""]
            bad = [(r, s) for r, s in _simulation_failures(sim)]
            if bad:
                L += ["| model | scenario | status | detail |", "|---|---|---|---|"]
                L += ["| %s | %s | %s | %s |" % (r["model"], s["name"], s["status"], s["detail"].replace("|", "/").replace("\n", " ")[:160]) for r, s in bad]
                L.append("")
            skipped = {}
            for r in sim["models"]:
                if r["status"] == "skipped":
                    skipped.setdefault(r["reason"], []).append(r["model"])
            if skipped:
                L += ["Not simulated:", ""] + ["- %s: %d models" % (k, len(v)) for k, v in sorted(skipped.items())] + [""]
    if report["diagnoses"]:
        L += ["## Diagnosis (rule-based classification, not a verified cause)", ""]
        L += ["- `%s`: **%s**. %s" % (d["where"], d["category"], d["hint"]) for d in report["diagnoses"]]
        L.append("")
    L += ["## What was NOT verified", ""] + ["- " + g for g in report["not_checked"]]
    return "\n".join(L) + "\n"


def save(report, outdir):
    os.makedirs(outdir, exist_ok=True)
    stamp = report["created"].replace(":", "").replace("-", "")[:15]
    paths = {}
    for ext, text in (("json", json.dumps(report, indent=2, default=str)), ("md", to_markdown(report))):
        p = os.path.join(outdir, "report-%s.%s" % (stamp, ext))
        open(p, "w", encoding="utf-8").write(text)
        paths[ext] = p
    open(os.path.join(outdir, "latest.json"), "w", encoding="utf-8").write(json.dumps(report, indent=2, default=str))
    return paths
