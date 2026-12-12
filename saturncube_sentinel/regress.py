"""Turn reproducible simulation failures into permanent regression tests."""
from __future__ import annotations

import os
import re

TEMPLATE = '''"""Regression test written by Sentinel: scenario {scenario!r} failed on {model!r}.

Failure when written: {detail}
Delete this file only when the scenario is no longer meaningful for the model.
"""
from saturncube_sentinel.scenarios import run_scenario


def test_{ident}():
    result = run_scenario({model!r}, {scenario!r}, plugins={plugins!r})
    assert result["status"] != "fail", result["detail"]
'''


def write_regressions(report, outdir):
    """One test file per failing scenario that reproduced when re-run alone. Returns the list of written paths."""
    sim = report.get("simulation") or {}
    written = []
    for r in sim.get("models", []):
        for s in r.get("scenarios", []):
            if s["status"] == "fail" and s.get("reproduced"):
                ident = re.sub(r"\W+", "_", "%s_%s" % (r["model"], s["name"]))
                path = os.path.join(outdir, "test_sentinel_%s.py" % ident)
                os.makedirs(outdir, exist_ok=True)
                open(path, "w", encoding="utf-8").write(TEMPLATE.format(scenario=s["name"], model=r["model"], ident=ident,
                                                                      detail=s["detail"].replace("\n", " ")[:300], plugins=sim.get("plugins", [])))
                written.append(path)
    return written
