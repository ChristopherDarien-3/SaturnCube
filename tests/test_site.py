import glob
import html
import importlib.util
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import mkdocs_hooks  # noqa: E402


@pytest.mark.parametrize("before,after", [
    ("```python no-run", "```python"), ("```text output", "```text"), ("```bash exit=1", "```bash"), ("```python file=my_models.py", '```python title="my_models.py"'),
    ("```python", "```python"), ("````python no-run", "````python"), ("```", "```"), ("plain text with ```inline``` code", "plain text with ```inline``` code"),
])
def test_the_hook_rewrites_only_opening_fences_with_harness_words(before, after):
    assert mkdocs_hooks.on_page_markdown(before) == after


def test_the_hook_leaves_fence_bodies_alone():
    page = "```python file=a.py\nprint('```python no-run')\n```\n"
    assert mkdocs_hooks.on_page_markdown(page) == "```python title=\"a.py\"\nprint('```python no-run')\n```\n"


@pytest.mark.skipif(importlib.util.find_spec("material") is None, reason="mkdocs-material is not installed (pip install -e '.[docs]')")
def test_the_site_builds_in_strict_mode_with_no_leaked_fence_text(tmp_path):
    r = subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "-f", os.path.join(ROOT, "mkdocs.yml"), "-d", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=240)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    pages = glob.glob(str(tmp_path / "**" / "index.html"), recursive=True)
    assert len(pages) >= 20
    for page in pages:
        text = open(page, encoding="utf-8").read()
        if "<article" not in text:
            continue
        body = text[text.index("<article"):text.index("</article>")]
        leaks = [html.unescape(m.group(0)) for m in re.finditer(r"```[^\n<]*", body)] + [w for w in ("no-run", "exit=", "text output") if w in body]
        assert not leaks, (page, leaks[:3])
