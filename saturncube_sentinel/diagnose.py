"""Rule-based diagnosis of a failure text, plus an optional hook for an external (for example AI) explainer.

The rules only classify; they never claim to know the cause. An explanation from a hook is stored under its own key and is
labelled as an unverified suggestion: Sentinel never treats it as evidence.
"""
from __future__ import annotations

import importlib
import re

RULES = [
    ("hidden_state", r"hidden state|same seed|identical results", "The model's output changes between identical calls: something inside it keeps state that predict should not change (a counter, a cache, a random draw that is not seeded)."),
    ("state_not_saved", r"loaded model predicts differently|loaded copy", "Saving and loading changed the predictions: some state is not saved (a tensor that is not a parameter or buffer, or an attribute that is rebuilt differently on load)."),
    ("timeout", r"timed out|timeout", "The run exceeded its time limit: an infinite loop, a very slow path, or a limit that is too small for this model."),
    ("missing_dependency", r"ModuleNotFoundError|No module named|ImportError", "An import failed: a dependency is missing or undeclared, or the package itself cannot be imported."),
    ("non_finite", r"\bnan\b|\binf\b|not finite|non-finite|overflow|NaN", "NaN or infinite values appeared: check normalisation, log/exp/division, learning rate and initial scale."),
    ("shape_mismatch", r"size mismatch|shape|mat1 and mat2|expected input|dimension|dimensions|broadcast|must match the size|cannot be multiplied", "Tensor shapes disagree: compare the input layout the model expects with what it was given."),
    ("api_misuse", r"unexpected keyword argument|missing \d+ required|takes \d+ positional|got multiple values", "A call does not match the function's signature: the constructor or method arguments changed."),
    ("serialization", r"pickle|Pickling|state_dict|load_state_dict|Missing key\(s\)|Unexpected key\(s\)|torch\.load|torch\.save", "Saving or loading failed: look for objects that cannot be pickled or a rebuilt module that differs from the saved one."),
    ("device", r"cuda|device|Expected all tensors to be on the same device", "A device mismatch or an unavailable device."),
    ("memory", r"MemoryError|out of memory|OOM|Cannot allocate", "The run ran out of memory."),
    ("index", r"IndexError|index \d+ is out of bounds|out of range", "An index went past the end of a sequence or axis: often an off-by-one or an empty input."),
    ("assertion", r"AssertionError|assert ", "A check inside the code or a test failed: read the assertion message for the expected and actual values."),
    ("zero_division", r"ZeroDivisionError|division by zero", "A division by zero: a count or a variance that can be zero, often on empty or constant input."),
]


def diagnose(text, scenario=None):
    """Classify a failure text. Returns {'category', 'hint', 'matched'}; category is 'unknown' if no rule matches."""
    body = text or ""
    for category, pattern, hint in RULES:
        m = re.search(pattern, body, re.IGNORECASE)
        if m:
            return {"category": category, "hint": hint, "matched": m.group(0)}
    return {"category": "unknown", "hint": "No rule matches; read the traceback.", "matched": ""}


def load_hook(spec):
    """'package.module:function' -> the function. The function receives a failure dict and returns a string."""
    if ":" not in spec:
        raise ValueError("a hook is written 'package.module:function', got %r" % spec)
    module, func = spec.split(":", 1)
    return getattr(importlib.import_module(module), func)


def explain(failure, hook):
    """Ask an external explainer about one failure. Returns {'text', 'status'}; failures of the hook are captured."""
    try:
        return {"status": "unverified suggestion", "text": str(hook(dict(failure)))}
    except Exception as e:  # a broken hook must not break verification
        return {"status": "hook failed", "text": "%s: %s" % (type(e).__name__, e)}
