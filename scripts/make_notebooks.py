"""Generate Colab/Jupyter notebooks from the tutorial pages.

    python scripts/make_notebooks.py           # rewrite docs/tutorials/notebooks/*.ipynb
    python scripts/make_notebooks.py --check   # exit 1 if any notebook is out of date

The notebooks read the same code blocks as tests/_docrun.py: prose becomes markdown cells, python blocks
become code cells, `file=NAME` blocks become %%writefile cells, bash blocks keep their `saturncube-sentinel`
lines as `!` commands, and printed output blocks are dropped (the notebook produces its own output).
The first code cell installs SaturnCube from git+https until it exists on PyPI. No Colab badge is added
yet: the notebooks are not on GitHub, and a badge would link to nothing.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import _docrun  # noqa: E402

SRC = ROOT / "docs" / "tutorials"
OUT = SRC / "notebooks"
INSTALL = '%pip install -q "git+https://github.com/ChristopherDarien-3/SaturnCube.git"'
METADATA = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "colab": {"provenance": []}}


def _lines(text):
    return text.rstrip("\n").splitlines(keepends=True)


def _markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(text)}


def notebook(page):
    """The notebook dict for one tutorial page (a pathlib path)."""
    text = page.read_text(encoding="utf-8")
    cells, pos, title = [], 0, page.stem
    for lang, tokens, code, (start, end) in _docrun.blocks(text):
        prose = text[pos:start].strip()
        if prose:
            if not cells and prose.startswith("# "):  # the page title becomes the notebook title
                title, prose = prose.split("\n", 1)[0][2:], prose.split("\n", 1)[1].strip()
            if prose:
                cells.append(_markdown(prose))
        pos = end
        files = [t[5:] for t in tokens if t.startswith("file=")]
        if lang == "python" and files:
            cells.append(_code("%%writefile " + files[0] + "\n" + code))  # not %-formatted: %% would collapse to %
        elif lang == "python":
            cells.append(_code(code))
        elif lang in ("bash", "sh", "console"):
            commands = [line.strip().lstrip("$ ").strip() for line in code.splitlines() if line.strip().startswith("saturncube-sentinel")]
            if commands:
                cells.append(_code("\n".join("!" + c for c in commands)))
        # text output blocks and no-run install snippets are dropped
    tail = text[pos:].strip()
    if tail:
        cells.append(_markdown(tail))
    head = _markdown("# %s\n\nGenerated from `docs/tutorials/%s.md` by `scripts/make_notebooks.py`. Run the cells in order; "
                     "the first one installs SaturnCube and needs a network connection." % (title, page.stem))
    return {"cells": [head, _code(INSTALL)] + cells, "metadata": METADATA, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for page in sorted(SRC.glob("*.md")):
        target = OUT / (page.stem + ".ipynb")
        text = json.dumps(notebook(page), indent=1, ensure_ascii=False) + "\n"
        if check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                stale.append(target.name)
        else:
            target.write_text(text, encoding="utf-8")
            print("wrote", target.relative_to(ROOT))
    if check:
        if stale:
            print("out of date: %s (run: python scripts/make_notebooks.py)" % ", ".join(stale))
            return 1
        print("all notebooks are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
