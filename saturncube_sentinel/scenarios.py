"""Simulation scenarios. This module runs INSIDE a worker process and imports the library under test; the parent never does.

Each scenario takes a `Case` and returns (status, detail) with status in pass / warn / fail / skip. An exception that a
scenario did not expect is a fail whose detail is the exception and the last frames of its traceback.
"""
from __future__ import annotations

import importlib
import os
import tempfile
import time
import traceback
import warnings

MODEL_ARGS = {}  # per-model constructor arguments from sentinel.json, set by the worker
PROFILES = {"vector": "tabular rows (n, 6)", "sequence": "sequences (n, 8, 3)", "vision": "images (n, 1, 8, 8)"}
SCENARIO_NAMES = ["fit_predict", "determinism", "batch_invariance", "gradients", "training_diagnostics", "extreme_inputs",
                  "repeated_predict", "save_load", "empty_input", "nan_input"]


def make_data(profile, n=48, seed=0):
    import numpy as np
    r = np.random.default_rng(seed)
    if profile == "vector":
        X = r.normal(size=(n, 6)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    elif profile == "sequence":
        X = r.normal(size=(n, 8, 3)).astype(np.float32)
        y = (X[:, :, 0].mean(1) > 0).astype(int)
    elif profile == "vision":
        X = r.normal(size=(n, 1, 8, 8)).astype(np.float32)
        y = (X.mean((1, 2, 3)) > 0).astype(int)
    else:
        raise ValueError("no data profile for %r" % profile)
    return X, y


class Case:
    def __init__(self, name, profile):
        import saturncube as sc
        self.sc, self.name, self.profile = sc, name, profile
        self.X, self.y = make_data(profile)

    def make(self, **extra):
        args = MODEL_ARGS.get(self.name, {})
        kw = dict(seed=0, epochs=3, verbose=False)
        kw.update(args)
        kw.update(extra)
        try:
            return self.sc.create(self.name, **kw)
        except TypeError as e:
            if "unexpected keyword" in str(e):  # a model without the common training options
                return self.sc.create(self.name, **args)
            raise

    def fitted(self, **extra):
        return self.make(**extra).fit(self.X, self.y)

    def proba(self, model, X=None):
        import numpy as np
        X = self.X if X is None else X
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(X), dtype=np.float64)
        return np.asarray(model.predict(X), dtype=np.float64)


def _clean_error(e):
    return isinstance(e, (ValueError, TypeError)) and len(str(e)) > 15


def fit_predict(c):
    import numpy as np
    m = c.fitted()
    pred = np.asarray(m.predict(c.X))
    if pred.shape[0] != len(c.X):
        return "fail", "predict returned %d rows for %d inputs" % (pred.shape[0], len(c.X))
    p = c.proba(m)
    if not np.isfinite(p).all():
        return "fail", "predictions contain NaN or infinity"
    if hasattr(m, "predict_proba") and p.ndim == 2 and not np.allclose(p.sum(1), 1.0, atol=1e-3):
        return "fail", "class probabilities do not sum to 1 (worst row sums to %.4f)" % p.sum(1)[np.abs(p.sum(1) - 1).argmax()]
    return "pass", "fitted on %d rows, predicted %s" % (len(c.X), tuple(pred.shape))


def determinism(c):
    import numpy as np
    a, b = c.proba(c.fitted()), c.proba(c.fitted())
    d = float(np.abs(a - b).max())
    return ("pass", "two seeded runs agree (max difference %.2e)" % d) if d <= 1e-4 else ("fail", "two runs with the same seed differ by %.3g" % d)


def batch_invariance(c):
    import numpy as np
    m = c.fitted()
    full = c.proba(m)
    rows = np.concatenate([c.proba(m, c.X[i:i + 1]) for i in range(5)])
    d = float(np.abs(full[:5] - rows).max())
    return ("pass", "single-row and batch predictions agree (%.2e)" % d) if d <= 1e-4 else \
        ("warn", "predicting one row alone differs from predicting it inside a batch by %.3g (legitimate only for models that use the whole batch)" % d)


def gradients(c):
    import torch
    m = c.fitted()
    module = getattr(m, "module", None)
    if module is None or not any(p.requires_grad for p in module.parameters()):
        return "skip", "no trainable torch parameters (the model does not learn by backpropagation)"
    xb = m._norm(m._as_x(c.X))[:16]
    module.train()
    module.zero_grad()
    out = module(xb)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if not out.requires_grad:
        return "skip", "the output is not differentiable: the model learns with its own rule, not backpropagation"
    out.float().pow(2).mean().backward()
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    got = [g for g in grads if g is not None]
    if any(not torch.isfinite(g).all() for g in got):
        return "fail", "a gradient is NaN or infinite"
    if not got:
        return "warn", "backward ran but no parameter received a gradient"
    nonzero = sum(1 for g in got if g.abs().max() > 0)
    if nonzero == 0:
        return "warn", "all %d gradients are exactly zero" % len(got)
    return "pass", "%d of %d parameter tensors received a non-zero finite gradient" % (nonzero, len(grads))


def training_diagnostics(c):
    import numpy as np
    m = c.fitted()
    loss = list((getattr(m, "history_", None) or {}).get("loss", []))
    if not loss:
        return "skip", "this model records no training loss"
    arr = np.asarray(loss, dtype=float)
    if not np.isfinite(arr).all():
        return "fail", "the recorded training loss contains NaN or infinity at epoch %d (non-finite values: the loss, not necessarily the weights)" % (int(np.flatnonzero(~np.isfinite(arr))[0]) + 1)
    report = getattr(m, "training_report", None)
    if report is not None and report().status != "ok":
        return "fail", "training_report() says %r after a normal fit" % report().status
    return "pass", "recorded training loss is finite (%d epochs, %.4g to %.4g)" % (len(arr), arr[0], arr[-1])


def extreme_inputs(c):
    import numpy as np
    m = c.fitted()
    p = c.proba(m, c.X * 1000.0)
    return ("pass", "outputs stay finite for inputs scaled by 1000") if np.isfinite(p).all() else \
        ("warn", "outputs contain NaN or infinity when inputs are scaled by 1000")


def repeated_predict(c):
    import numpy as np
    m = c.fitted()
    a, b = c.proba(m), c.proba(m)
    return ("pass", "two predict calls on the same model give identical results") if np.array_equal(a, b) else \
        ("fail", "predicting twice on the same fitted model gives different results (hidden state changes during predict)")


def save_load(c):
    import numpy as np
    m = c.fitted()
    path = os.path.join(tempfile.mkdtemp(prefix="sentinel_"), "m.pt")
    m.save(path)
    m2 = type(m).load(path)
    d = float(np.abs(c.proba(m) - c.proba(m2)).max())
    return ("pass", "save/load round trip agrees (%.2e)" % d) if d <= 1e-5 else ("fail", "a loaded model predicts differently (max difference %.3g)" % d)


def empty_input(c):
    try:
        c.make().fit(c.X[:0], c.y[:0])
    except Exception as e:
        return ("pass", "empty training data raises %s: %s" % (type(e).__name__, str(e)[:100])) if _clean_error(e) else \
            ("warn", "empty training data raises %s: %s (not a clear ValueError)" % (type(e).__name__, str(e)[:100]))
    return "warn", "empty training data was accepted silently"


def nan_input(c):
    X = c.X.copy()
    X.reshape(len(X), -1)[0, 0] = float("nan")
    try:
        c.make().fit(X, c.y)
    except Exception as e:
        return ("pass", "NaN in the inputs raises %s: %s" % (type(e).__name__, str(e)[:100])) if _clean_error(e) else \
            ("warn", "NaN in the inputs raises %s: %s (not a clear ValueError)" % (type(e).__name__, str(e)[:100]))
    return "warn", "NaN in the inputs was accepted silently"


FUNCS = {f.__name__: f for f in (fit_predict, determinism, batch_invariance, gradients, training_diagnostics, extreme_inputs,
                                 repeated_predict, save_load, empty_input, nan_input)}


def _tail(exc):
    frames = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return "".join(frames[-3:])[-1200:]


def profile_of(cls):
    return cls.family if getattr(cls, "family", None) in PROFILES else None


def import_plugins(plugins):
    for p in plugins or []:
        importlib.import_module(p)


def run_model(name, scenarios=None, plugins=None):
    """Run the scenarios on one registry entry. Returns a dict with status 'covered' or 'skipped'."""
    warnings.filterwarnings("ignore")
    import numpy as np  # noqa: F401
    import saturncube as sc
    from saturncube.base import REGISTRY, BaseModel
    cls = REGISTRY[name]
    out = {"model": name, "family": getattr(cls, "family", None), "scenarios": []}
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        out.update(status="skipped", reason="not a BaseModel (an agent, tool or wrapper): the generic scenarios do not apply")
        return out
    profile = profile_of(cls)
    if profile is None:
        out.update(status="skipped", reason="no generic input profile for the %r family yet" % out["family"])
        return out
    out["profile"] = profile
    try:
        case = Case(name, profile)
        case.make()
    except Exception as e:
        needs_args = isinstance(e, TypeError) and "required" in str(e)
        if needs_args:
            out.update(status="skipped", reason="needs constructor arguments: %s" % str(e)[:120])
        else:
            out.update(status="covered", scenarios=[{"name": "construct", "status": "fail", "detail": "%s: %s" % (type(e).__name__, e), "trace": _tail(e), "seconds": 0.0}])
        return out
    out["status"] = "covered"
    for sname in scenarios or SCENARIO_NAMES:
        t0 = time.perf_counter()
        try:
            status, detail = FUNCS[sname](case)
            rec = {"name": sname, "status": status, "detail": detail}
        except Exception as e:
            rec = {"name": sname, "status": "fail", "detail": "%s: %s" % (type(e).__name__, str(e)[:300]), "trace": _tail(e)}
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        out["scenarios"].append(rec)
    return out


def run_scenario(name, scenario, plugins=None):
    """One scenario on one model (used by generated regression tests). Returns {'status', 'detail'}."""
    import_plugins(plugins)
    r = run_model(name, [scenario], plugins)
    if r["status"] == "skipped":
        return {"status": "skip", "detail": r["reason"]}
    return {"status": r["scenarios"][0]["status"], "detail": r["scenarios"][0]["detail"]}
