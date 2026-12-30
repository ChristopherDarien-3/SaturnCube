"""Use your own Rust functions from Python. SaturnCube writes the PyO3 wrapper, builds with maturin and imports it.

    // fast_ops.rs
    pub fn distance(a: f64, b: f64) -> f64 { (a * a + b * b).sqrt() }

    import saturncube as sc
    ops = sc.rust.load("fast_ops.rs")
    ops.distance(3.0, 4.0)        # 5.0

Every top-level ``pub fn`` is exported; PyO3 converts the argument and return types, so only types PyO3 understands work.
Your Rust is compiled as written (Python is not translated). Needs a Rust toolchain (https://rustup.rs) and
``pip install "saturncube[rust]"``. Building compiles and runs code, including dependencies' build scripts: only load
Rust you trust.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import sys
import sysconfig
import tempfile
import zipfile

from . import optional_import
from ._commands import run

PYO3 = "0.30"
_HINT = "Install Rust from https://rustup.rs, then open a new terminal."
# comments, strings, raw strings and character literals, tried in this order at each position
_NOISE = re.compile(r'(?P<block>/\*)|//[^\n]*|r(#*)".*?"\2|"(?:\\.|[^"\\])*"|\'(?:\\[^\n\']+|[^\\\'\n])\'', re.S)


def _blank(source):
    """`source` with comments and literals replaced by spaces, so positions and line breaks stay the same."""
    out, position = list(source), 0
    while True:
        match = _NOISE.search(source, position)
        if match is None:
            return "".join(out)
        end = match.end()
        if match.group("block"):  # block comments nest in Rust
            depth = 1
            for mark in re.compile(r"/\*|\*/").finditer(source, end):
                depth += 1 if mark.group() == "/*" else -1
                end = mark.end()
                if not depth:
                    break
        out[match.start():end] = [c if c == "\n" else " " for c in source[match.start():end]]
        position = end


def _exports(source):
    """[(position, name)] of every top-level `pub fn` (not methods, not private functions)."""
    code, found, depth, last = _blank(source), [], 0, 0
    for match in re.finditer(r"\bpub\s+fn\s+(\w+)\s*(<?)", code):
        between = code[last:match.start()]
        depth, last = depth + between.count("{") - between.count("}"), match.start()
        if depth:
            continue
        name = match.group(1)
        if match.group(2):
            raise ValueError("pub fn %s is generic; PyO3 cannot export generic functions" % name)
        found.append((match.start(), name))
    return found


def _wrap(source, module):
    """The crate's lib.rs: your source with #[pyfunction] on each exported function, plus the module."""
    functions = _exports(source)
    if not functions:
        raise ValueError("no top-level `pub fn` found to export")
    pieces, previous = [], 0
    for position, name in functions:
        attributes = re.search(r"(?:#\[[^\]]*\]\s*)*\Z", _blank(source)[:position]).group(0)
        marked = "pyfunction" in attributes
        pieces.append(source[previous:position] + ("" if marked else "#[pyo3::pyfunction]\n"))
        previous = position
    pieces.append(source[previous:])
    adds = "\n".join("        m.add_function(pyo3::wrap_pyfunction!(%s, m)?)?;" % name for _, name in functions)
    return ("".join(pieces) + "\n\n#[pyo3::pymodule]\nmod %s {\n    use pyo3::prelude::*;\n    use super::*;\n\n"
            "    #[pymodule_init]\n    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {\n"
            "%s\n        Ok(())\n    }\n}\n" % (module, adds))


def build(path, dependencies=None, pyo3=PYO3, cache_dir=None, release=True):
    """Compile a .rs file and return the path of the extension module. An unchanged file is not rebuilt.
    dependencies: extra crates, e.g. {"rayon": "1"}."""
    with open(path, encoding="utf-8") as f:
        source = f.read()
    dependencies = {"pyo3": pyo3, **(dependencies or {})}
    for name, version in dependencies.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not isinstance(version, str):
            raise ValueError("dependencies must map a crate name to a version string, got %r: %r" % (name, version))
    key = hashlib.sha256(json.dumps([source, dependencies, release, sys.version, sysconfig.get_platform()],
                                    sort_keys=True).encode()).hexdigest()[:16]
    stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    module = "sc_rust_%s_%s" % (stem, key)
    cache = os.path.join(cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "saturncube", "rust"), module)
    built = [p for suffix in importlib.machinery.EXTENSION_SUFFIXES for p in glob.glob(os.path.join(cache, module + suffix))]
    if built:
        return built[0]
    lib = _wrap(source, module)
    optional_import("maturin", "rust", "building Rust extensions")
    if shutil.which("cargo") is None:
        raise RuntimeError("cargo was not found on PATH. " + _HINT)
    with tempfile.TemporaryDirectory() as crate:
        os.makedirs(os.path.join(crate, "src"))
        with open(os.path.join(crate, "Cargo.toml"), "w", encoding="utf-8") as f:
            f.write('[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n\n[lib]\ncrate-type = ["cdylib"]\n\n'
                    "[dependencies]\n%s\n" % (module, "\n".join('%s = %s' % (n, json.dumps(v))
                                                                  for n, v in sorted(dependencies.items()))))
        with open(os.path.join(crate, "src", "lib.rs"), "w", encoding="utf-8") as f:
            f.write(lib)
        # one shared target folder, so dependencies are compiled once
        env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(os.path.dirname(cache), "_target"))
        command = [sys.executable, "-m", "maturin", "build", "--interpreter", sys.executable,
                   "--out", os.path.join(crate, "wheels")] + (["--release"] if release else [])
        run(command, _HINT, capture=True, cwd=crate, env=env)
        wheel = glob.glob(os.path.join(crate, "wheels", "*.whl"))[0]
        os.makedirs(cache, exist_ok=True)
        with zipfile.ZipFile(wheel) as z:
            for name in z.namelist():
                file = os.path.basename(name)
                if file.startswith(module) and file.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
                    with z.open(name) as src, open(os.path.join(cache, file), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    return os.path.join(cache, file)
    raise RuntimeError("the build produced no extension module")


def load(path, **options):
    """build() the .rs file and import it. Takes the same options."""
    built = build(path, **options)
    name = os.path.basename(built).split(".")[0]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, built)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module
