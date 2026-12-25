"""The documentation is tested: runnable pages are executed, outputs are real, and links point at files that exist."""
import glob
import os
import re

import pytest

import _docrun

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNABLE = ["README.md", "docs/index.md", "docs/TRAINING_DIAGNOSTICS.md", "docs/LANGUAGE_MODELS.md", "docs/guide/research.md"] + sorted(glob.glob(os.path.join("docs", "tutorials", "*.md")))
SLOW = {"docs/tutorials/02-comparing-architectures.md", "docs/tutorials/05-verify-your-models.md"}
LINKED = [p for p in glob.glob(os.path.join(ROOT, "**", "*.md"), recursive=True) if "/site/" not in p and "/.sentinel/" not in p and "/node_modules/" not in p]
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
GITHUB = re.compile(r"https://github\.com/ChristopherDarien-3/SaturnCube/(?:blob|tree)/(?:main|HEAD)/([^)\s#]+)")


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


# ------------------------------------------------------------------------------ the pages run ---
@pytest.mark.parametrize("page", [pytest.param(p, marks=pytest.mark.slow) if p.replace(os.sep, "/") in SLOW else p for p in RUNNABLE])
def test_every_code_block_on_the_page_runs(page, tmp_path):
    _docrun.run(read(page), str(tmp_path))


@pytest.mark.parametrize("page", RUNNABLE)
def test_no_output_placeholder_was_left_unfilled(page):
    assert not re.search(r"```text output\n\.\.\.\n```", read(page)), "run: python scripts/fill_outputs.py " + page


@pytest.mark.parametrize("page", RUNNABLE)
def test_every_runnable_page_has_at_least_one_executed_block(page):
    assert any(lang in ("python", "bash") and "no-run" not in tokens for lang, tokens, _, _ in _docrun.blocks(read(page)))


# ------------------------------------------------------------------------------------- links ---
def _links(path):
    text = FENCE.sub("", open(path, encoding="utf-8").read())
    return re.findall(r"\]\(([^)\s]+)\)", text)


@pytest.mark.parametrize("path", sorted(LINKED), ids=lambda p: os.path.relpath(p, ROOT))
def test_relative_links_point_at_files_that_exist(path):
    missing = []
    for target in _links(path):
        if re.match(r"^(https?:|mailto:|#)", target):
            continue
        local = target.split("#")[0]
        if local and not os.path.exists(os.path.normpath(os.path.join(os.path.dirname(path), local))):
            missing.append(target)
    assert not missing, missing


@pytest.mark.parametrize("path", [os.path.join(ROOT, p) for p in ("README.md", "docs/INSTALL.md", "docs/TROUBLESHOOTING.md", "CONTRIBUTING.md")])
def test_github_links_point_at_files_that_exist_in_this_tree(path):
    text = open(path, encoding="utf-8").read()
    missing = [m for m in GITHUB.findall(text) if not os.path.exists(os.path.join(ROOT, m.rstrip("/")))]
    assert not missing, missing


def test_the_readme_stays_a_landing_page_with_absolute_links_only():
    text = read("README.md")
    assert len(text) < 12000, "the README grew past a landing page: move detail into docs/"
    relative = [t for t in _links(os.path.join(ROOT, "README.md")) if not re.match(r"^(https?:|mailto:|#)", t)]
    assert relative == [], "the README is the PyPI description: use absolute links " + str(relative)
    assert "Status: v%s" % ".".join(__import__("saturncube").__version__.split(".")[:2]) in text and "License" not in re.findall(r"^#+ .*", text, re.M)


# ---------------------------------------------------------------------------------- the harness ---
PAGE = """# t

```python
x = 41
print("a", x)
```

```text output
old
```

```python no-run
raise RuntimeError("not executed")
```

```python file=made.py
VALUE = 7
```

```python
import made
print(made.VALUE + x)
```

```text output
old
```
"""


def test_the_harness_runs_blocks_in_one_namespace_writes_files_and_skips_no_run(tmp_path):
    results = _docrun.run(PAGE, str(tmp_path))
    assert results[0] == "a 41\n" and results[4] == "48\n" and 2 not in results
    assert (tmp_path / "made.py").read_text() == "VALUE = 7\n"


def test_fill_outputs_replaces_only_output_blocks_that_follow_an_executed_block_and_scrubs_paths(tmp_path):
    results = _docrun.run(PAGE, str(tmp_path))
    filled = _docrun.fill_outputs(PAGE, results, {"41": "FORTY-ONE"})
    assert "```text output\na FORTY-ONE\n```" in filled and "```text output\n48\n```" in filled and "old" not in filled
    assert 'raise RuntimeError("not executed")' in filled


def test_a_failing_block_is_reported_with_its_number_and_code(tmp_path):
    with pytest.raises(AssertionError, match=r"(?s)python block 1 failed: ZeroDivisionError.*1 / 0"):
        _docrun.run("```python\nprint(1)\n```\n\n```python\n1 / 0\n```\n", str(tmp_path))


def test_a_sentinel_command_block_checks_its_expected_exit_code(tmp_path):
    page = "```bash exit=3\nsaturncube-sentinel --version\n```\n"
    with pytest.raises(AssertionError, match="exited 0, expected 3"):
        _docrun.run(page, str(tmp_path))
    assert "Sentinel" in _docrun.run("```bash\nsaturncube-sentinel --version\n```\n", str(tmp_path))[0]
