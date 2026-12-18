"""Worker process: python -m saturncube_sentinel._worker --progress FILE [--plugin MOD] [--scenarios a,b] --models m1,m2 | --list

Writes JSON lines to the progress file so the parent can see which model was running if this process hangs or dies.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback


def emit(fh, obj):
    fh.write(json.dumps(obj, default=str) + "\n")
    fh.flush()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", required=True)
    ap.add_argument("--plugin", action="append", default=[])
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--config", default="")
    a = ap.parse_args(argv)
    from . import scenarios as S
    if a.config:
        S.MODEL_ARGS.update(json.load(open(a.config, encoding="utf-8")).get("model_args", {}))
    with open(a.progress, "a", encoding="utf-8") as fh:
        try:
            import saturncube as sc
            from saturncube.base import REGISTRY
            before = set(REGISTRY)
            S.import_plugins(a.plugin)
            added = sorted(set(REGISTRY) - before)
        except BaseException as e:  # a broken library is a finding, not a crash
            emit(fh, {"event": "registry_error", "error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-1500:]})
            return 0
        # Importing torch and the library can take longer than a short --stall on a slow machine. This event resets
        # the parent's stall timer, so it measures a stalled model, not start-up time.
        emit(fh, {"event": "ready"})
        if a.list:
            names = sc.available(include_hidden=True)
            emit(fh, {"event": "registry", "version": getattr(sc, "__version__", None),
                      "models": [{"name": n, "family": getattr(REGISTRY[n], "family", None)} for n in names], "added_by_plugins": added})
            return 0
        wanted = [m for m in a.models.split(",") if m]
        names = a.scenarios.split(",") if a.scenarios else None
        for m in wanted:
            emit(fh, {"event": "start", "model": m})
            try:
                emit(fh, {"event": "result", "model": m, "result": S.run_model(m, names, a.plugin)})
            except BaseException as e:
                emit(fh, {"event": "result", "model": m, "result": {"model": m, "status": "covered", "scenarios": [
                    {"name": "worker", "status": "fail", "detail": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-1200:], "seconds": 0.0}]}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
