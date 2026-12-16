"""Static checks of a repository, using only the standard library (nothing here imports the library under test)."""
from __future__ import annotations

import ast
import fnmatch
import os
import re
import sys
import sysconfig

SKIP_DIRS = {".git", ".hg", "__pycache__", "build", "dist", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", ".sentinel", "node_modules"}
DIST_NAMES = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow", "cv2": "opencv-python", "bs4": "beautifulsoup4"}
NON_PACKAGE_DIRS = {"tests", "test", "examples", "scripts", "docs", "benchmarks"}


def _finding(level, check, path, message):
    return {"level": level, "check": check, "path": path, "message": message}


def py_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for f in sorted(filenames):
            if f.endswith(".py"):
                yield os.path.join(dirpath, f)


def check_syntax(root):
    findings, n = [], 0
    for path in py_files(root):
        n += 1
        try:
            with open(path, "rb") as fh:
                compile(fh.read(), path, "exec")
        except SyntaxError as e:
            findings.append(_finding("fail", "syntax", os.path.relpath(path, root), "%s (line %s)" % (e.msg, e.lineno)))
        except (ValueError, UnicodeDecodeError) as e:
            findings.append(_finding("fail", "syntax", os.path.relpath(path, root), "cannot be compiled: %s" % e))
    return findings, n


def check_forbidden(root, patterns):
    findings = []
    for path in py_files(root):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        for pat in patterns:
            if fnmatch.fnmatch(rel, pat):
                findings.append(_finding("fail", "forbidden_file", rel, "matches the forbidden pattern %r (a stale file that must not be in the repository)" % pat))
    return findings


def _is_stdlib(name):
    names = getattr(sys, "stdlib_module_names", None)
    if names is not None:
        return name in names or name in sys.builtin_module_names
    import importlib.util
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    origin = spec.origin or ""
    return origin in ("built-in", "frozen") or (origin.startswith(sysconfig.get_paths()["stdlib"]) and "site-packages" not in origin)


def _norm(dist):
    return re.sub(r"[-_.]+", "-", dist).lower()


def declared_dependencies(root):
    """(hard, optional) sets of normalised distribution names from pyproject.toml, or (None, None) if there is none."""
    path = os.path.join(root, "pyproject.toml")
    if not os.path.isfile(path):
        return None, None
    text = open(path, encoding="utf-8").read()
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        data = tomllib.loads(text).get("project", {})
        hard = data.get("dependencies", [])
        opt = [d for v in data.get("optional-dependencies", {}).values() for d in v]
    except Exception:  # no TOML parser (Python < 3.11 without tomli): fall back to reading the quoted requirement strings
        def block(start_pat):
            m = re.search(start_pat, text, re.S)
            return re.findall(r"\"([^\"]+)\"", m.group(1)) if m else []
        hard = block(r"^dependencies\s*=\s*\[(.*?)\]")
        sect = re.search(r"\[project\.optional-dependencies\](.*?)(?:\n\[|\Z)", text, re.S)
        opt = re.findall(r"\"([^\"]+)\"", sect.group(1)) if sect else []

    def name(req):
        return _norm(re.split(r"[<>=!~\[; ]", req.strip(), 1)[0])
    return {name(r) for r in hard}, {name(r) for r in opt}


def package_dirs(root):
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "__init__.py")) and d not in NON_PACKAGE_DIRS and d not in SKIP_DIRS)


def _catches_import_error(node):
    names = set()
    for h in node.handlers:
        t = h.type
        for n in (t.elts if isinstance(t, ast.Tuple) else [t]):
            names.add(getattr(n, "id", None) if n is not None else "BaseException")
    return bool(names & {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})


def _imports(path):
    """[(top-level module, 'hard' | 'lazy')]; hard = at module level and not inside try/if; lazy = anything else.
    An import inside `try: ... except ImportError` is a guarded fallback and is not reported at all."""
    try:
        tree = ast.parse(open(path, "rb").read(), path)
    except SyntaxError:
        return []
    out = []

    def visit(node, hard):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                out.extend((a.name.split(".")[0], "hard" if hard else "lazy") for a in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level == 0 and child.module:
                    out.append((child.module.split(".")[0], "hard" if hard else "lazy"))
            elif isinstance(child, ast.Try) and _catches_import_error(child):
                for stmt in child.orelse + child.finalbody + [x for h in child.handlers for x in h.body]:
                    visit(ast.Module(body=[stmt], type_ignores=[]), False)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Try, ast.If, ast.With)):
                visit(child, False if not isinstance(child, ast.ClassDef) else hard)
            else:
                visit(child, hard)
    visit(tree, True)
    return out


def check_dependencies(root):
    """Imports in the library's own packages that are not declared in pyproject.toml."""
    hard, opt = declared_dependencies(root)
    if hard is None:
        return [_finding("warn", "dependencies", "pyproject.toml", "no pyproject.toml: declared dependencies were not checked")], 0
    own = set(package_dirs(root))
    findings, seen = [], 0
    for pkg in sorted(own):
        for path in py_files(os.path.join(root, pkg)):
            for mod, kind in _imports(path):
                seen += 1
                if mod in own or mod == "__future__" or _is_stdlib(mod):
                    continue
                dist = _norm(DIST_NAMES.get(mod, mod))
                rel = os.path.relpath(path, root)
                if dist in hard:
                    continue
                if dist in opt:
                    if kind == "hard":
                        findings.append(_finding("fail", "dependencies", rel, "%r is only an optional dependency but is imported at module level (importing the package fails without it)" % mod))
                    continue
                findings.append(_finding("fail" if kind == "hard" else "warn", "dependencies", rel,
                                         "%r is imported %s but is not declared in pyproject.toml" % (mod, "at module level" if kind == "hard" else "lazily")))
    return findings, seen


def _version_package(root):
    """The package that defines the distribution's version, from pyproject's `attr = "pkg.__version__"`, or None."""
    path = os.path.join(root, "pyproject.toml")
    if os.path.isfile(path):
        m = re.search(r"attr\s*=\s*[\"']([\w.]+)\.__version__[\"']", open(path, encoding="utf-8").read())
        if m:
            return m.group(1).split(".")[0]
    return None


POSIX_ONLY_MODULES = {"resource", "fcntl", "pwd", "grp", "termios", "tty", "pty", "syslog", "posix", "readline", "curses", "nis", "spwd"}
POSIX_ONLY_ATTRS = {"os": {"fork", "forkpty", "killpg", "setsid", "getuid", "geteuid", "getgid", "getegid", "getpgid", "setpgid", "setpgrp",
                           "getpgrp", "nice", "wait3", "wait4", "mkfifo", "chown"},
                    "signal": {"SIGKILL", "SIGALRM", "SIGHUP", "SIGUSR1", "SIGUSR2", "SIGSTOP", "SIGCONT", "SIGQUIT", "alarm", "setitimer",
                               "pthread_kill"}}


def check_portability(root, strict=False):
    """Windows portability of the library's own packages. An unguarded module-level import of a POSIX-only module makes
    the package unimportable on Windows (a failure when `strict`, else a warning). A POSIX-only attribute such as
    `os.killpg` is a warning unless the same file also tests for it with `hasattr(module, "name")`."""
    findings = []
    for pkg in package_dirs(root):
        for path in py_files(os.path.join(root, pkg)):
            rel = os.path.relpath(path, root)
            try:
                text = open(path, encoding="utf-8").read()
                tree = ast.parse(text, path)
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            for mod, kind in _imports(path):
                if mod in POSIX_ONLY_MODULES:
                    if kind == "hard":
                        findings.append(_finding("fail" if strict else "warn", "portability", rel,
                                                 "%r is POSIX-only and imported at module level without a try/except ImportError: "
                                                 "the package cannot be imported on Windows" % mod))
                    else:
                        findings.append(_finding("warn", "portability", rel, "%r is POSIX-only (imported inside a function or condition): check the Windows path" % mod))
            guarded = set(re.findall(r"hasattr\(\s*(\w+)\s*,\s*[\"'](\w+)[\"']", text))
            reported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    mod, attr = node.value.id, node.attr
                    if attr in POSIX_ONLY_ATTRS.get(mod, ()) and (mod, attr) not in guarded and (mod, attr) not in reported:
                        reported.add((mod, attr))
                        findings.append(_finding("warn", "portability", rel, "%s.%s does not exist on Windows (line %d): guard it with hasattr(%s, %r) or a platform check"
                                                 % (mod, attr, node.lineno, mod, attr)))
    return findings


def _versions(root):
    pkg_versions = {}
    for pkg in package_dirs(root):
        init = os.path.join(root, pkg, "__init__.py")
        m = re.search(r"^__version__\s*=\s*[\"']([^\"']+)[\"']", open(init, encoding="utf-8").read(), re.M)
        if m:
            pkg_versions[pkg] = m.group(1)
    return pkg_versions


def check_version_consistency(root):
    """__version__ in the package, the newest numbered CHANGELOG heading, and the README status line must agree."""
    findings, versions = [], _versions(root)
    if not versions:
        return [_finding("warn", "version", "", "no __version__ found in a package __init__.py")]
    main = _version_package(root)
    if main and main not in versions:
        return [_finding("fail", "version", "pyproject.toml", "pyproject takes the version from %r but it has no __version__" % main)]
    version = versions[main] if main else next(iter(versions.values()))
    if not main and len(set(versions.values())) > 1:
        findings.append(_finding("warn", "version", "", "several packages define __version__ and pyproject does not say which one is the distribution's: %s" % versions))
    change = os.path.join(root, "CHANGELOG.md")
    if os.path.isfile(change):
        heads = [h for h in re.findall(r"^##\s+v?(\d+\.\d+(?:\.\d+)?\S*)", open(change, encoding="utf-8").read(), re.M)]
        if heads and heads[0] != version:
            findings.append(_finding("fail", "version", "CHANGELOG.md", "newest numbered heading is %s but __version__ is %s" % (heads[0], version)))
    readme = os.path.join(root, "README.md")
    if os.path.isfile(readme):
        m = re.search(r"Status:\s*v(\d+\.\d+)", open(readme, encoding="utf-8").read())
        if m and not version.startswith(m.group(1)):
            findings.append(_finding("warn", "version", "README.md", "status line says v%s but __version__ is %s" % (m.group(1), version)))
    return findings


def run_static(root, forbid=(), portable=False):
    """All static checks. Returns {'findings': [...], 'files_compiled': n, 'imports_checked': n}.
    portable=True makes an unguarded POSIX-only import a failure (the library promises to import on Windows)."""
    syntax, n_files = check_syntax(root)
    deps, n_imports = check_dependencies(root)
    return {"findings": syntax + check_forbidden(root, forbid) + deps + check_version_consistency(root) + check_portability(root, portable),
            "files_compiled": n_files, "imports_checked": n_imports}
