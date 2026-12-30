"""Generate the HTML code maps in docs/diagrams from the saturncube source.

    python scripts/make_diagrams.py            # write docs/diagrams
    python scripts/make_diagrams.py --check    # regenerate in memory and fail if anything is stale
    python scripts/make_diagrams.py --out DIR  # write somewhere else

The source is read with ast only: nothing is imported or executed. Every page is a pure function of the
files under saturncube/, so the output is deterministic (sorted everywhere) and a drift test can check it.

What it writes:
    index.html          what is here and a table of every module
    dfd.html            the data flow: level 0 by hand, level 1 from the imports of all 39 files
    activity.html       activity diagrams for the main workflows
    usecase.html        actors and use cases
    classes.html        an inheritance class diagram per module
    modules/<name>.html one flowchart page per source file (classes, functions, imports, calls)
"""
from __future__ import annotations

import argparse
import ast
import html
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "saturncube")
OUT = os.path.join(ROOT, "docs", "diagrams")

# The 39 modules, grouped the way the documentation groups the families. A new module must be added here,
# so an unclassified file is an error instead of silently missing from the data flow diagram.
LAYERS = [
    ("Core interface", ["saturncube", "saturncube.base", "saturncube.layers", "saturncube._docs",
                        "saturncube.architecture", "saturncube.module_graph", "saturncube.trainer"]),
    ("Model families", ["saturncube.vector", "saturncube.sequence", "saturncube.attention", "saturncube.memory",
                        "saturncube.metric", "saturncube.meta", "saturncube.graph", "saturncube.classical",
                        "saturncube.spiking", "saturncube.vision"]),
    ("Training and evaluation", ["saturncube.optim", "saturncube.rules", "saturncube.strategies",
                                 "saturncube.unsupervised", "saturncube.deeprl", "saturncube.rl",
                                 "saturncube.ensemble", "saturncube.calibration", "saturncube.evaluation",
                                 "saturncube.lm", "saturncube.data", "saturncube.text", "saturncube.detection"]),
    ("Research tools", ["saturncube.pycode", "saturncube.search", "saturncube.symbolic", "saturncube.retrieval",
                        "saturncube.cognition", "saturncube.verify", "saturncube.codegen", "saturncube.experiment"]),
    ("Optional integrations", ["saturncube.integrations", "saturncube.integrations.huggingface",
                               "saturncube.integrations.mlflow", "saturncube.integrations.opencv",
                               "saturncube.integrations.detectors",
                               "saturncube.integrations.rust", "saturncube.integrations.serving",
                               "saturncube.integrations.docker", "saturncube.integrations.kubernetes",
                               "saturncube.integrations._commands"]),
]


# --------------------------------------------------------------------------------------- the source model
class Defn:
    """A function or a method, with the calls it makes (as written, e.g. 'self._fit' or 'torch.stack')."""

    def __init__(self, name, doc, lineno, args, calls, registered="", owner=""):
        self.name, self.doc, self.lineno, self.args, self.calls = name, doc, lineno, args, calls
        self.registered, self.owner = registered, owner

    @property
    def qualname(self):
        return (self.owner + "." + self.name) if self.owner else self.name

    @property
    def signature(self):
        return "%s(%s)" % (self.name, ", ".join(self.args))


class ClassDefn:
    """A class, its bases (as written), its methods and its registry name if @register decorated it."""

    def __init__(self, name, bases, doc, lineno, methods, registered=""):
        self.name, self.bases, self.doc, self.lineno, self.methods = name, bases, doc, lineno, methods
        self.registered = registered


class Import:
    """One imported module: local means inside saturncube; names are the symbols brought in."""

    def __init__(self, module, names, local):
        self.module, self.names, self.local = module, sorted(names), local


class ModuleInfo:
    """One source file: what it defines and what it imports."""

    def __init__(self, path, name, doc, lines, classes, functions, import_nodes):
        self.path, self.name, self.doc, self.lines = path, name, doc, lines
        self.classes, self.functions, self.import_nodes = classes, functions, import_nodes
        self.imports = []

    @property
    def short(self):
        return self.name[len("saturncube."):] if self.name.startswith("saturncube.") else self.name

    @property
    def key(self):
        return module_key(self.name)

    @property
    def n_methods(self):
        return sum(len(c.methods) for c in self.classes)


def module_key(name):
    """'saturncube.integrations.huggingface' -> 'integrations__huggingface' (used in file names)."""
    short = name[len("saturncube."):] if name.startswith("saturncube.") else name
    return short.replace(".", "__") or "init"


def module_href(name, prefix=""):
    return prefix + "modules/" + module_key(name) + ".html"


def doc_of(node):
    return ast.get_docstring(node, clean=True) or ""


def first_paragraph(text):
    return text.split("\n\n")[0].strip() if text else ""


def dotted(node):
    """'torch.nn.Module' for the expression torch.nn.Module; '' for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = dotted(node.value)
        return (head + "." + node.attr) if head else node.attr
    if isinstance(node, ast.Call):
        return dotted(node.func)
    return ""


def calls_of(node):
    return {d for d in (dotted(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)) if d}


def args_of(fn, drop_first=False):
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args]
    if drop_first and names:
        names = names[1:]                       # self / cls
    if a.vararg:
        names.append("*" + a.vararg.arg)
    names += [x.arg for x in a.kwonlyargs]
    if a.kwarg:
        names.append("**" + a.kwarg.arg)
    return names


def register_label(node):
    """'mlp · vector' for @register('mlp', family='vector'), else ''."""
    for dec in getattr(node, "decorator_list", []):
        if isinstance(dec, ast.Call) and dotted(dec.func) == "register":
            bits = []
            if dec.args and isinstance(dec.args[0], ast.Constant):
                bits.append(str(dec.args[0].value))
            for kw in dec.keywords:
                if kw.arg == "family" and isinstance(kw.value, ast.Constant):
                    bits.append(str(kw.value.value))
            return " · ".join(bits)
    return ""


def find_files(root=PKG):
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            if not f.endswith(".py"):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            parts = rel[:-3].split("/")
            name = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
            files[name] = path
    return files


def parse_module(name, path):
    text = open(path, encoding="utf-8").read()
    tree = ast.parse(text, path)
    classes, functions, import_nodes = [], [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [Defn(m.name, doc_of(m), m.lineno, args_of(m, drop_first=True), calls_of(m), owner=node.name)
                       for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            classes.append(ClassDefn(node.name, [dotted(b) for b in node.bases], doc_of(node), node.lineno,
                                     methods, register_label(node)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(Defn(node.name, doc_of(node), node.lineno, args_of(node), calls_of(node), register_label(node)))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            import_nodes.append(node)
    rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
    return ModuleInfo(rel, name, doc_of(tree), len(text.splitlines()), classes, functions, import_nodes)


def resolve_imports(m, mods):
    """Merge the import statements into Import(target module or external package, names, local?)."""
    merged = {}
    for node in m.import_nodes:
        if isinstance(node, ast.Import):                     # import numpy as np / import torch.nn
            for alias in node.names:
                top = alias.name.split(".")[0]
                merged.setdefault(top, set())
        elif node.level:                                    # from .base import X / from . import sub
            parts = m.name.split(".")
            anchor = ".".join(parts[:len(parts) - node.level])
            if not anchor:
                continue
            base = anchor + "." + node.module if node.module else anchor
            for alias in node.names:
                sub = base + "." + alias.name
                if sub in mods:
                    merged.setdefault(sub, set())
                elif base in mods:
                    merged.setdefault(base, set()).add(alias.name)
        elif node.module != "__future__":                    # from torch import nn
            merged.setdefault(node.module.split(".")[0], set())
    return [Import(k, v, k in mods) for k, v in sorted(merged.items())]


def analyze(root=PKG):
    mods = {name: parse_module(name, path) for name, path in find_files(root).items()}
    for m in mods.values():
        m.imports = resolve_imports(m, mods)
    unknown = sorted(set(mods) - {n for _, names in LAYERS for n in names})
    if unknown:
        raise SystemExit("new module(s) not grouped in LAYERS: %s" % ", ".join(unknown))
    return mods


# --------------------------------------------------------------------------------------------- the HTML
CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1f2328; --muted:#57606a; --line:#d0d7de; --card:#f6f8fa; --accent:#0969da; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3; --muted:#8d96a0; --line:#30363d; --card:#161b22; --accent:#58a6ff; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { border-bottom:1px solid var(--line); padding:12px 24px; display:flex; gap:18px; flex-wrap:wrap; align-items:baseline; }
header a, main a { color: var(--accent); text-decoration:none; }
header a:hover, main a:hover { text-decoration: underline; }
header .brand { font-weight:650; }
main { max-width:1100px; margin:0 auto; padding:24px 24px 90px; }
h1 { font-size:26px; margin:6px 0 2px; }
h2 { font-size:20px; margin:34px 0 8px; border-bottom:1px solid var(--line); padding-bottom:6px; }
h3 { font-size:16px; margin:22px 0 4px; }
p.meta { color: var(--muted); margin:2px 0 10px; }
.card { border:1px solid var(--line); border-radius:8px; padding:12px 16px; margin:14px 0; background:var(--card); }
.card.doc pre { white-space: pre-wrap; margin:0; font:13px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace; }
code, pre { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 13px; }
table { border-collapse: collapse; width:100%; margin:8px 0; }
th, td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color: var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
td.num { text-align:right; white-space:nowrap; color:var(--muted); }
.diagram { border:1px solid var(--line); border-radius:8px; padding:10px; margin:14px 0; overflow-x:auto; background:var(--bg); }
.diagram pre.mermaid { margin:0; background:transparent; white-space:pre; }
.chip { display:inline-block; border:1px solid var(--line); border-radius:999px; padding:0 8px; margin:1px 2px; font-size:12px; color:var(--muted); }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:12px; }
.grid .card { margin:0; }
.grid .card h3 { margin-top:0; }
footer { border-top:1px solid var(--line); color:var(--muted); padding:12px 24px; font-size:13px; margin-top:40px; }
"""

MERMAID = """<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
mermaid.initialize({ startOnLoad: true, securityLevel: "loose", theme: "base",
  flowchart: { htmlLabels: true, curve: "basis", useMaxWidth: false },
  class: { useMaxWidth: false, hideEmptyMembersBox: true },
  themeVariables: { fontFamily: "system-ui, sans-serif", lineColor: "#8b949e", primaryColor: "#eef3fb",
                    primaryBorderColor: "#4a6fa5", primaryTextColor: "#0b1f3a" } });
</script>"""

NAV = [("index.html", "All files"), ("dfd.html", "Data flow"), ("activity.html", "Activity"),
       ("usecase.html", "Use cases"), ("classes.html", "Classes")]


def esc(text):
    return html.escape(str(text), quote=True)


def nid(text):
    return re.sub(r"\W", "_", text)


def shell(title, body, prefix=""):
    nav = "".join(' <a href="%s%s">%s</a>' % (prefix, href, esc(label)) for href, label in NAV)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>%s - SaturnCube code maps</title>\n<style>%s</style>\n</head>\n<body>\n"
            "<header><a class=\"brand\" href=\"%sindex.html\">SaturnCube code maps</a>%s</header>\n"
            "<main>\n%s</main>\n<footer>Generated from the source by <code>scripts/make_diagrams.py</code>. "
            "Diagrams render with Mermaid from a CDN; without internet the diagram source stays readable.</footer>\n"
            "%s\n</body>\n</html>\n") % (esc(title), CSS, prefix, nav, body, MERMAID)


def diagram(mermaid_source, caption=""):
    cap = "<p class=\"meta\">%s</p>" % esc(caption) if caption else ""
    return "%s<div class=\"diagram\"><pre class=\"mermaid\">\n%s\n</pre></div>\n" % (cap, esc(mermaid_source))


# --------------------------------------------------------------------------------- per-file flowcharts
def module_flowchart(m, mods):
    """A flowchart of one file: imports, definitions, inheritance and the calls between them."""
    lines = ["flowchart TB",
             "  classDef mod fill:#1f6feb,color:#fff,stroke:#1f6feb;",
             "  classDef cls fill:#e8f0fb,stroke:#4a6fa5,color:#0b1f3a;",
             "  classDef fn fill:#fdf3d8,stroke:#b58a1f,color:#3a2c00;",
             "  classDef imported fill:#eef7ee,stroke:#4a8a4a,color:#0b2a0b;",
             "  classDef ext fill:#f4f4f5,stroke:#9ca3af,color:#4b5563,stroke-dasharray:4 3;",
             "  M[\"%s\"]:::mod" % m.name]
    local = [i for i in m.imports if i.local]
    ext = [i for i in m.imports if not i.local]
    if local or ext:
        lines.append("  subgraph IMP[\"imports\"]")
        lines.append("    direction LR")
        for imp in local:
            lines.append("    I_%s[\"%s\"]:::imported" % (nid(imp.module), imp.module.replace("saturncube.", "")))
        for imp in ext:
            lines.append("    X_%s[\"%s\"]:::ext" % (nid(imp.module), imp.module))
        lines.append("  end")
        for imp in local:
            lines.append("  M ==> I_%s" % nid(imp.module))
        for imp in ext:
            lines.append("  M -.-> X_%s" % nid(imp.module))
    lines.append("  subgraph DEF[\"defines\"]")
    lines.append("    direction TB")
    for c in m.classes:
        label = c.name
        if c.registered:
            label += "<br/>" + c.registered
        if c.methods:
            label += "<br/>" + "%d methods" % len(c.methods)
        lines.append("    C_%s[\"%s\"]:::cls" % (nid(c.name), label))
    for f in m.functions:
        label = f.name + "()"
        if f.registered:
            label += "<br/>" + f.registered
        lines.append("    F_%s[\"%s\"]:::fn" % (nid(f.name), label))
    lines.append("  end")
    # inheritance: a local base is an edge between classes, an imported one points at its module, an
    # unknown one is an external base node (declared once)
    defs = {c.name: c for c in m.classes}
    imported = {}
    for imp in m.imports:
        for n in imp.names:
            imported[n] = imp
    external = set()
    for c in m.classes:
        for b in c.bases:
            b = b.split("[")[0]
            if b in defs:
                lines.append("  C_%s -->|extends| C_%s" % (nid(b), nid(c.name)))
            elif b.split(".")[-1] in imported and imported[b.split(".")[-1]].local:
                imp = imported[b.split(".")[-1]]
                lines.append("  I_%s -->|\"provides %s\"| C_%s" % (nid(imp.module), b.split(".")[-1], nid(c.name)))
            else:
                external.add(b)
                lines.append("  C_%s -->|extends| E_%s" % (nid(c.name), nid(b)))
    for b in sorted(external):
        lines.append("  E_%s[\"%s\"]:::ext" % (nid(b), b))
    # calls between definitions of this file (methods count for their class)
    local_names = set(defs) | {f.name for f in m.functions}

    def targets(owner_name, calls):
        found = set()
        for call in calls:
            head = call.split(".")[0]
            if head in ("self", "cls", "super", "int", "str", "float", "bool", "list", "dict", "set", "tuple"):
                continue
            name = call if call in local_names else head
            if name in local_names and name != owner_name:
                found.add(name)
        return found

    for c in m.classes:
        for t in sorted(targets(c.name, set().union(*[x.calls for x in c.methods]) if c.methods else set())):
            lines.append("  C_%s -.->|\"uses\"| %s_%s" % (nid(c.name), "C" if t in defs else "F", nid(t)))
    for f in m.functions:
        for t in sorted(targets(f.name, f.calls)):
            lines.append("  F_%s -.->|\"uses\"| %s_%s" % (nid(f.name), "C" if t in defs else "F", nid(t)))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ page pieces
def imports_section(m, mods, prefix=""):
    if not m.imports:
        return ""
    rows = []
    for imp in m.imports:
        if imp.local:
            where = '<a href="%s">%s</a>' % (module_href(imp.module, prefix), esc(imp.module))
        else:
            where = esc(imp.module)
        names = ", ".join("<code>%s</code>" % esc(n) for n in imp.names) if imp.names else "-"
        rows.append("<tr><td>%s</td><td>%s</td></tr>" % (where, names))
    return "<h2>Imports</h2>\n<table><tr><th>Module</th><th>Names</th></tr>%s</table>\n" % "".join(rows)


def classes_section(m, mods, prefix=""):
    if not m.classes:
        return ""
    out = ["<h2>Classes</h2>"]
    for c in m.classes:
        out.append('<h3 id="%s">%s</h3>' % (esc(nid(c.name)), esc(c.name)))
        chips = []
        if c.registered:
            chips.append('<span class="chip">registry: %s</span>' % esc(c.registered))
        chips.append('<span class="chip">line %d</span>' % c.lineno)
        for b in c.bases:
            chips.append('<span class="chip">extends %s</span>' % esc(b))
        out.append('<p>%s</p>' % " ".join(chips))
        if first_paragraph(c.doc):
            out.append("<p>%s</p>" % esc(first_paragraph(c.doc)))
        if c.methods:
            rows = "".join('<tr><td><code>%s</code></td><td class="num">%d</td><td>%s</td></tr>'
                           % (esc(x.signature), x.lineno, esc(first_paragraph(x.doc))) for x in c.methods)
            out.append("<table><tr><th>Method</th><th>Line</th><th>What it does</th></tr>%s</table>" % rows)
    return "\n".join(out)


def functions_section(m):
    if not m.functions:
        return ""
    rows = "".join('<tr><td><code>%s</code></td><td class="num">%d</td><td>%s</td></tr>'
                   % (esc(f.signature), f.lineno, esc(first_paragraph(f.doc))) for f in m.functions)
    return "<h2>Functions</h2>\n<table><tr><th>Function</th><th>Line</th><th>What it does</th></tr>%s</table>\n" % rows


def module_page(m, mods):
    body = ["<h1>%s</h1>" % esc(m.path),
            '<p class="meta">%d lines · %d classes · %d functions · %d methods</p>' % (m.lines, len(m.classes), len(m.functions), m.n_methods)]
    if m.doc:
        body.append('<div class="card doc"><pre>%s</pre></div>' % esc(m.doc))
    body.append("<h2>Flow</h2>")
    body.append(diagram(module_flowchart(m, mods),
                        "Solid arrows are inheritance, dotted arrows are calls between the definitions of this file, "
                        "thick arrows are imports."))
    body.append(imports_section(m, mods, "../"))
    body.append(classes_section(m, mods, "../"))
    body.append(functions_section(m))
    return shell(m.path, "\n".join(body), prefix="../")


# ------------------------------------------------------------------------------------------ overview pages
def index_page(mods):
    stats = sum(m.lines for m in mods.values()), sum(len(m.classes) for m in mods.values()), \
        sum(len(m.functions) for m in mods.values()), sum(m.n_methods for m in mods.values())
    cards = "".join('<div class="card"><h3><a href="%s">%s</a></h3><p>%s</p></div>' % c for c in [
        ("dfd.html", "Data flow (DFD)", "What data moves through SaturnCube: the level 0 picture by hand, and level 1 generated from the imports of all 39 files."),
        ("activity.html", "Activity diagrams", "The steps of the main workflows: training, the inside of fit, composing an architecture, verifying with Sentinel."),
        ("usecase.html", "Use cases", "Who uses SaturnCube for what, with the include and extend relations."),
        ("classes.html", "Class diagrams", "The inheritance hierarchy, one diagram per module."),
        ("modules/base.html", "Per-file flowcharts", "Every source file on its own page: imports, classes, functions, and the calls between them."),
    ])
    rows = []
    for title, names in LAYERS:
        for n in names:
            m = mods[n]
            rows.append('<tr><td><a href="%s">%s</a></td><td>%s</td><td class="num">%d</td><td class="num">%d</td><td class="num">%d</td></tr>'
                        % (module_href(n), esc(m.short), esc(first_paragraph(m.doc)), m.lines, len(m.classes), len(m.functions)))
    body = ["<h1>SaturnCube code maps</h1>",
            '<p class="meta">%d files · %d lines · %d classes · %d functions · %d methods · generated from the source</p>' % ((len(mods),) + stats),
            "<p>These pages are for reading the source. Each file gets a flowchart of what it defines and what it "
            "imports, and the overview pages show the data flow, the main activities, the use cases and the class "
            "hierarchies. Everything is generated by <code>scripts/make_diagrams.py</code>, so it describes the code "
            "as it is, not as it was.</p>",
            '<div class="grid">%s</div>' % cards,
            "<h2>Every module</h2>",
            "<table><tr><th>Module</th><th>Summary</th><th>Lines</th><th>Classes</th><th>Functions</th></tr>%s</table>" % "".join(rows)]
    return shell("Code maps", "\n".join(body))


DFD_LEVEL0 = """flowchart LR
  R(["Researcher / developer"])
  S(["Sentinel in CI or by a maintainer"])
  P1["Prepare data<br/>load_dataset, Dataset.prepare"]
  P2["Choose or compose a model<br/>sc.create, sc.Architecture"]
  P3["Train<br/>fit, fit_lm, partial_fit"]
  P4["Evaluate and compare<br/>evaluate, benchmark"]
  P5["Persist<br/>save, load"]
  P6["Verify<br/>saturncube-sentinel"]
  D1[("Model registry<br/>REGISTRY, model catalog")]
  D2[("Trained weights<br/>checkpoints")]
  D3[("Reports<br/>TrainingReport, BenchmarkResult")]
  D4[("Sentinel report")]
  R -->|"tables, text, images"| P1
  P1 -->|"prepared arrays"| P2
  D1 -->|"model classes and options"| P2
  P2 -->|"configured model"| P3
  P3 -->|"weights"| P5
  P3 -->|"loss history, gradient norms"| D3
  P5 --> D2
  D2 -->|"reloaded model"| P4
  P3 -->|"trained model"| P4
  P4 -->|"metrics, paired differences"| D3
  D3 --> R
  R -->|"repository"| P6
  P6 --> D4
  D4 --> S
  S -->|"fixes"| R"""


ACTIVITIES = [
    ("Train and evaluate a model", "The everyday loop, including what happens when training diverges.",
     """flowchart TD
  A((start)) --> B["Load or prepare X, y"]
  B --> C["Pick a model: sc.MLP(...) or sc.create(name)"]
  C --> D["fit(X, y)"]
  D --> E{"TrainingDivergedError?"}
  E -->|"yes"| F["Lower lr, set clip_grad_norm, inspect the inputs"]
  F --> D
  E -->|"no"| G["predict / evaluate on held-out rows"]
  G --> H{"Compare more models?"}
  H -->|"yes"| C
  H -->|"no"| I["benchmark(models, X, y) for paired differences"]
  I --> J["save(path), keep the report"]
  J --> K((end))"""),
    ("Inside BaseModel.fit", "The real control flow of base.py, read from the code.",
     """flowchart TD
  S((start)) --> E1{"X empty?"}
  E1 -->|"yes"| ERR["ValueError: at least one training row"]
  E1 -->|"no"| B1{"network built?"}
  B1 -->|"no"| INIT["_init: infer task, classes, build module, optimizer"]
  B1 -->|"yes"| N
  INIT --> N["_norm(X), _encode(y): also for val_data"]
  N --> CB["callbacks on_train_begin"]
  CB --> F["_fit"]
  F --> PAT["patience; hold out val_split if validation is needed"]
  PAT --> OPT["make_optimizer"]
  OPT --> EP{"epoch left?"}
  EP -->|"yes"| SH["shuffle rows, cut into batches"]
  SH --> BA{"batch left?"}
  BA -->|"yes"| TB["_train_batch: strategies, forward, loss + aux + penalties, backward, record and clip grads, step"]
  TB --> FIN{"loss finite?"}
  FIN -->|"no"| DIV["record it, raise TrainingDivergedError"]
  FIN -->|"yes"| BA
  BA -->|"no"| GG["_finish_epoch_grads, append the train loss"]
  GG --> VL{"validation data?"}
  VL -->|"yes"| V["val loss; early stopping may save the best weights"]
  VL -->|"no"| CBE
  V --> CBE["callbacks on_epoch_end"]
  CBE --> EP
  EP -->|"no"| REST["restore the best weights if saved"]
  REST --> END((end))"""),
    ("Compose an architecture", "Building a stack of blocks and validating it before training.",
     """flowchart TD
  A((start)) --> B["Pick blocks: sc.available_blocks()"]
  B --> C["Define or register a block: sc.register_block"]
  C --> D["sc.Architecture(blocks, hidden=...)"]
  D --> E{"validate=True?"}
  E -->|"yes"| F["dry run: shapes, widths, causality, adapters"]
  E -->|"no"| G
  F --> G["fit(X, y)"]
  G --> H["summary() and evaluate"]
  H --> I((end))"""),
    ("Verify with Sentinel", "What `saturncube-sentinel check` does and what its verdicts mean.",
     """flowchart TD
  A((start)) --> B["Static checks: syntax, dependencies, portability, version"]
  B --> C["Run the repository's own tests in a subprocess"]
  C --> D["Simulation scenarios in worker processes"]
  D --> E{"What ran?"}
  E -->|"all three stages and passed"| V["VERIFIED"]
  E -->|"the requested stages passed"| P["PASSED"]
  E -->|"a stage failed"| F["FAILED"]
  E -->|"could not run"| I["INCOMPLETE"]
  V --> R["Report, always listing what was NOT verified"]
  P --> R
  F --> R
  I --> R
  R --> Z((end))"""),
]


USECASES = [
    ("uc_try", "Try an architecture on data"),
    ("uc_compare", "Compare architectures fairly"),
    ("uc_compose", "Compose a custom architecture"),
    ("uc_repeat", "Make an experiment repeatable"),
    ("uc_diagnose", "Diagnose a training run"),
    ("uc_finetune", "Fine-tune a pretrained model"),
    ("uc_track", "Track runs and benchmarks"),
    ("uc_text", "Work with text and images"),
    ("uc_verify", "Verify models and the repository"),
    ("uc_package", "Package and install"),
]


def usecase_diagram():
    lines = ["flowchart LR",
             "  classDef actor fill:#f4f4f5,stroke:#6b7280,color:#111;",
             "  classDef uc fill:#e8f0fb,stroke:#4a6fa5,color:#0b1f3a;",
             "  RES([\"Researcher\"]):::actor",
             "  DEV([\"Developer\"]):::actor",
             "  MAI([\"Maintainer\"]):::actor",
             "  CI([\"CI\"]):::actor",
             "  subgraph SYS[\"SaturnCube\"]",
             "    direction TB"]
    for key, label in USECASES:
        lines.append("    %s([\"%s\"]):::uc" % (key, label))
    lines += ["  end",
              "  RES --> uc_try", "  RES --> uc_compare", "  RES --> uc_compose", "  RES --> uc_repeat",
              "  RES --> uc_diagnose", "  RES --> uc_finetune", "  RES --> uc_track",
              "  DEV --> uc_compose", "  DEV --> uc_finetune", "  DEV --> uc_text", "  DEV --> uc_package", "  DEV --> uc_track",
              "  MAI --> uc_verify", "  MAI --> uc_package", "  MAI --> uc_track",
              "  CI --> uc_verify",
              "  uc_compare -.->|\"«include»\"| uc_try",
              "  uc_diagnose -.->|\"«extend»\"| uc_try",
              "  uc_finetune -.->|\"«include»\"| uc_text",
              "  uc_compare -.->|\"«include»\"| uc_repeat",
              "  uc_verify -.->|\"«include»\"| uc_repeat"]
    return "\n".join(lines)


def dfd_page(mods):
    rows = []
    for title, names in LAYERS:
        for n in names:
            m = mods[n]
            for imp in m.imports:
                if imp.local:
                    rows.append("<tr><td>%s</td><td>%s</td><td>%s</td></tr>"
                                % (esc(m.short), esc(imp.module.replace("saturncube.", "")),
                                   ", ".join("<code>%s</code>" % esc(x) for x in imp.names) or "-"))
    body = ["<h1>Data flow</h1>",
            "<p>Two views of the same system. Level 0 is the conceptual data flow: the people, the processes "
            "and the stores. Level 1 is generated from the source: every module is a process, and an arrow means "
            "that one file imports (uses the data or code of) another.</p>",
            "<h2>Level 0: what moves through SaturnCube</h2>",
            diagram(DFD_LEVEL0, "Entities are stadiums, processes rectangles, data stores cylinders."),
            "<h2>Level 1: the module graph of all 39 files</h2>",
            diagram(module_graph(mods), "One node per source file, grouped as in the documentation; an arrow is an import."),
            "<h2>Imports, file by file</h2>",
            "<table><tr><th>From</th><th>To</th><th>Names</th></tr>%s</table>" % "".join(rows)]
    return shell("Data flow", "\n".join(body))


def module_graph(mods):
    lines = ["flowchart LR"]
    for title, names in LAYERS:
        lines.append("  subgraph L_%s[\"%s\"]" % (nid(title), title))
        lines.append("    direction TB")
        for n in names:
            lines.append("    G_%s[\"%s\"]" % (nid(n), mods[n].short))
        lines.append("  end")
    for n in sorted(mods):
        for imp in mods[n].imports:
            if imp.local and imp.module in mods and imp.module != n:
                lines.append("  G_%s --> G_%s" % (nid(n), nid(imp.module)))
    return "\n".join(lines)


def activity_page():
    body = ["<h1>Activity diagrams</h1>",
            "<p>The steps of the main workflows, with the decisions the code actually makes.</p>"]
    for title, intro, chart in ACTIVITIES:
        body.append("<h2>%s</h2>" % esc(title))
        body.append("<p>%s</p>" % esc(intro))
        body.append(diagram(chart))
    return shell("Activity", "\n".join(body))


def usecase_page():
    rows = "".join("<tr><td>%s</td><td>%s</td></tr>" % (esc(label), esc(where)) for label, where in [
        ("Try an architecture on data", "every model family; see the model catalog"),
        ("Compare architectures fairly", "evaluation.benchmark"),
        ("Compose a custom architecture", "architecture.Architecture, register_block"),
        ("Make an experiment repeatable", "base.seed, data.split_indices, evaluation.walk_forward_splits"),
        ("Diagnose a training run", "base.TrainingReport, TrainingDivergedError, clip_grad_norm"),
        ("Fine-tune a pretrained model", "integrations.huggingface, integrations.peft (LoRA)"),
        ("Track runs and benchmarks", "integrations.mlflow"),
        ("Work with text and images", "text.TextModel, integrations.opencv"),
        ("Verify models and the repository", "saturncube_sentinel"),
        ("Package and install", "pyproject.toml, RELEASING.md"),
    ])
    body = ["<h1>Use cases</h1>",
            "<p>Who uses SaturnCube for what. The actors are outside the system; the use cases are what they can do "
            "with it. Include means the base use case always runs it, extend means it runs only in some situations.</p>",
            diagram(usecase_diagram(), "Actors are stadiums on the left, use cases inside the system boundary."),
            "<h2>Where each use case lives</h2>",
            "<table><tr><th>Use case</th><th>Implemented by</th></tr>%s</table>" % rows]
    return shell("Use cases", "\n".join(body))


def classes_page(mods):
    sections = []
    toc = []
    for n in sorted(mods):
        m = mods[n]
        if not m.classes:
            continue
        toc.append('<a href="#%s">%s</a>' % (esc(nid(m.short)), esc(m.short)))
        sections.append('<h2 id="%s">%s</h2>' % (esc(nid(m.short)), esc(m.short)))
        sections.append(diagram(class_diagram(m, mods)))
        local = {c.name for c in m.classes}
        external = sorted({b for c in m.classes for b in c.bases if b.split("[")[0] not in local})
        if external:
            sections.append('<p class="meta">Bases outside this file: %s</p>'
                            % " ".join('<span class="chip">%s</span>' % esc(b) for b in external))
    body = ["<h1>Class diagrams</h1>",
            "<p>Inheritance only, one diagram per module. A class with a stereotype extends something outside "
            "its module (the stereotype names it). Methods are on each file's own page.</p>",
            "<p>%s</p>" % " · ".join(toc),
            "\n".join(sections)]
    return shell("Classes", "\n".join(body))


def class_diagram(m, mods):
    local = {c.name for c in m.classes}
    lines = ["classDiagram", "  direction TB"]
    for c in m.classes:
        lines.append("  class %s" % c.name)
    for c in m.classes:
        for b in c.bases:
            b = b.split("[")[0]
            if b in local:
                lines.append("  %s <|-- %s" % (b, c.name))
            else:
                lines.append("  %s : <<%s>>" % (c.name, b))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- main
def build_pages(mods):
    pages = {"index.html": index_page(mods), "dfd.html": dfd_page(mods), "activity.html": activity_page(),
             "usecase.html": usecase_page(), "classes.html": classes_page(mods)}
    for n in sorted(mods):
        pages["modules/%s.html" % module_key(n)] = module_page(mods[n], mods)
    return pages


def read(path):
    # universal newlines: a checkout with core.autocrlf (CRLF) must compare equal to the LF we write
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the HTML code maps in docs/diagrams.")
    ap.add_argument("--check", action="store_true", help="fail if a page is stale instead of writing")
    ap.add_argument("--out", default=OUT, help="output directory (default: docs/diagrams)")
    args = ap.parse_args(argv)
    pages = build_pages(analyze())
    if args.check:
        stale = [name for name, text in sorted(pages.items())
                 if not os.path.isfile(os.path.join(args.out, name)) or read(os.path.join(args.out, name)) != text]
        extra = sorted(os.path.relpath(os.path.join(d, f), args.out).replace(os.sep, "/")
                       for d, _, fs in os.walk(args.out) for f in fs if f.endswith(".html")
                       if os.path.relpath(os.path.join(d, f), args.out).replace(os.sep, "/") not in pages)
        for name in stale:
            print("stale:", name)
        for name in extra:
            print("no longer generated:", name)
        if stale or extra:
            print("run: python scripts/make_diagrams.py")
            return 1
        print("all %d diagram pages are current" % len(pages))
        return 0
    for name, text in sorted(pages.items()):
        write(os.path.join(args.out, name), text)
    for d, _, fs in os.walk(args.out):
        for f in fs:
            rel = os.path.relpath(os.path.join(d, f), args.out).replace(os.sep, "/")
            if f.endswith(".html") and rel not in pages:
                os.remove(os.path.join(d, f))
                print("removed:", rel)
    print("wrote %d pages to %s" % (len(pages), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
