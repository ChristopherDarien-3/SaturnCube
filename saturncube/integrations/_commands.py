"""Run an external tool, with a clear error when it is missing or fails."""
from __future__ import annotations

import shutil
import subprocess


def run(command, install_hint, capture=False, cwd=None, env=None, input=None):
    """Run `command` (a list; no shell). Returns its stdout when capture=True."""
    executable = shutil.which(command[0])
    if executable is None:
        raise RuntimeError("%r was not found on PATH. %s" % (command[0], install_hint))
    done = subprocess.run([executable] + list(command[1:]), cwd=cwd, env=env, input=input, text=True, encoding="utf-8",
                          errors="replace", capture_output=capture)
    if done.returncode:
        detail = (done.stderr or done.stdout or "see the output above")[-4000:]
        raise RuntimeError("%s failed (exit code %d):\n%s" % (" ".join(command[:3]), done.returncode, detail))
    return done.stdout
