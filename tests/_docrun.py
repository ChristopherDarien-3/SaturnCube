"""Runs the code blocks of a Markdown page, in order, in one namespace, and returns what each block printed.

Fence grammar (the text after the language on the opening fence line):
    ```python                    executed (all python blocks share one namespace)
    ```python no-run             shown only
    ```python file=my_models.py  written to that file in the working directory, not executed
    ```bash / ```console         lines that start with `saturncube-sentinel` are executed as `python -m saturncube_sentinel ...`
    ```bash exit=1               the expected exit code of those commands (default 0)
    ```bash no-run               shown only
    ```text                     never executed (a ```text output block follows a python block and is filled by scripts/fill_outputs.py)
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import subprocess
import sys
import warnings

FENCE = re.compile(r"^```([\w-]*)[ \t]*([^\n]*)\n(.*?)^```[ \t]*$", re.S | re.M)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blocks(text):
    """[(language, info tokens, code, (start, end))] for every fenced block."""
    return [(m.group(1), m.group(2).split(), m.group(3), m.span()) for m in FENCE.finditer(text)]


def _expected_exit(tokens):
    for t in tokens:
        if t.startswith("exit="):
            return int(t[5:])
    return 0


def run(text, cwd, timeout=300):
    """Execute the page. Returns {block index: captured stdout}. Raises AssertionError naming the block on a failure."""
    namespace = {"__name__": "__doc__"}
    out = {}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([p for p in (ROOT, os.environ.get("PYTHONPATH", "")) if p]))
    previous = os.getcwd()
    os.chdir(cwd)
    sys.path.insert(0, cwd)                   # so a page can write a module with file= and import it in a later block
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, (lang, tokens, code, _) in enumerate(blocks(text)):
                if "no-run" in tokens:
                    continue
                files = [t[5:] for t in tokens if t.startswith("file=")]
                if lang == "python" and files:
                    with open(files[0], "w", encoding="utf-8") as fh:
                        fh.write(code)
                elif lang == "python":
                    buffer = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(buffer):
                            exec(compile(code, "<block %d>" % i, "exec"), namespace)
                    except Exception as e:
                        raise AssertionError("python block %d failed: %s: %s\n--- block ---\n%s" % (i, type(e).__name__, e, code)) from e
                    out[i] = buffer.getvalue()
                elif lang in ("bash", "sh", "console"):
                    printed = []
                    for line in code.splitlines():
                        line = line.strip().lstrip("$ ").strip()
                        if not line.startswith("saturncube-sentinel"):
                            continue
                        argv = [sys.executable, "-m", "saturncube_sentinel"] + shlex.split(line)[1:]
                        r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout)
                        expected = _expected_exit(tokens)
                        if r.returncode != expected:
                            raise AssertionError("block %d: `%s` exited %d, expected %d\n%s" % (i, line, r.returncode, expected, (r.stdout + r.stderr)[-1500:]))
                        printed.append(r.stdout)
                    out[i] = "".join(printed)
    finally:
        os.chdir(previous)
        if cwd in sys.path:
            sys.path.remove(cwd)
        for name in [m for m, mod in sys.modules.items() if getattr(mod, "__file__", None) and os.path.dirname(os.path.abspath(mod.__file__)) == os.path.abspath(cwd)]:
            del sys.modules[name]             # modules a page wrote into its working directory must not leak into other pages
    return out


def fill_outputs(text, results, scrub=None):
    """Replace the body of every ```text output block that follows an executed block with what that block printed."""
    found = list(FENCE.finditer(text))
    pieces, last = [], 0
    for k, m in enumerate(found):
        if m.group(1) == "text" and "output" in m.group(2).split() and k > 0 and (k - 1) in results and results[k - 1].strip():
            body = "\n".join(line.rstrip() for line in results[k - 1].strip("\n").splitlines())
            for old, new in (scrub or {}).items():
                body = body.replace(old, new)
            pieces.append(text[last:m.start()] + "```text output\n" + body + "\n```")
            last = m.end()
    pieces.append(text[last:])
    return "".join(pieces)
