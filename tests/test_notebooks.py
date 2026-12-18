"""The Colab/Jupyter notebooks are generated from the tutorials and must not drift from them (scripts/make_notebooks.py)."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TUTORIALS = ROOT / "docs" / "tutorials"
NOTEBOOKS = TUTORIALS / "notebooks"


def cells(name):
    return json.loads((NOTEBOOKS / (name + ".ipynb")).read_text(encoding="utf-8"))["cells"]


def test_the_notebooks_are_up_to_date_with_the_pages():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_notebooks.py"), "--check"],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_tutorial_has_a_notebook_that_starts_with_a_title_and_an_install_cell():
    pages = sorted(p.stem for p in TUTORIALS.glob("*.md"))
    assert pages and sorted(p.stem for p in NOTEBOOKS.glob("*.ipynb")) == pages
    for page in pages:
        cs = cells(page)
        assert cs[0]["cell_type"] == "markdown" and "".join(cs[0]["source"]).startswith("# ")
        assert cs[1]["cell_type"] == "code" and "pip install" in "".join(cs[1]["source"]) and "git+https" in "".join(cs[1]["source"])
        assert all(c["cell_type"] in ("markdown", "code") for c in cs)
        code = ["".join(c["source"]) for c in cs if c["cell_type"] == "code"]
        assert len(code) > 2 and all(c.strip() for c in code)
        assert not any(c.startswith("```text") for c in code)          # printed outputs are not copied in


def test_file_blocks_become_writefile_cells_and_sentinel_commands_become_bang_cells():
    code = ["".join(c["source"]) for c in cells("05-verify-your-models") if c["cell_type"] == "code"]
    assert sum(c.startswith("%%writefile my_models.py") for c in code) == 2
    assert any(c.startswith("!saturncube-sentinel") for c in code)
