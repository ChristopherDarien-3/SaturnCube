"""Sentinel: verification for a Python library, run from the outside.

Sentinel executes code and collects evidence; it never decides that something works by reading it. It runs the test suite
in a subprocess, runs simulation scenarios on every registered model in separate worker processes, checks the repository
statically (syntax, undeclared imports, version drift, files that must not exist) and writes a report that says what was
verified and, just as importantly, what was not.

It does not import the library it checks in its own process, so a broken library is a finding, not a crash. Process
isolation, time limits and a scrubbed environment are NOT a security sandbox: run untrusted contributions in a container.
"""
__version__ = "0.2.0"
