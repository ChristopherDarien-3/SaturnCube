"""The generated code maps in docs/diagrams: current, complete and internally linked."""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAGRAMS = os.path.join(ROOT, "docs", "diagrams")


def pages():
    return sorted(glob.glob(os.path.join(DIAGRAMS, "**", "*.html"), recursive=True))


def test_every_page_is_current():
    # the generator is deterministic and reads only the source, so byte equality is a fair check
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_diagrams.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_source_file_has_a_page():
    sources = sorted(os.path.relpath(p, ROOT).replace(os.sep, "/")
                     for p in glob.glob(os.path.join(ROOT, "saturncube", "**", "*.py"), recursive=True)
                     if "__pycache__" not in p)
    documented = sorted(re.search(r"<h1>([^<]+)</h1>", open(p, encoding="utf-8").read()).group(1)
                        for p in glob.glob(os.path.join(DIAGRAMS, "modules", "*.html")))
    assert documented == sources


def test_every_link_points_at_a_generated_file():
    for page in pages():
        text = open(page, encoding="utf-8").read()
        assert text.startswith("<!doctype html>") and text.rstrip().endswith("</html>"), page
        for chunk in text.split('<pre class="mermaid">')[1:]:   # every diagram closes before the next one opens
            assert "</pre>" in chunk.split("<pre")[0], "an unclosed diagram in " + page
        for href in re.findall(r'href="([^"#]+)"', text):
            if re.match(r"^[a-z]+:", href):
                continue
            target = os.path.normpath(os.path.join(os.path.dirname(page), href))
            assert os.path.exists(target), "%s links to a missing %s" % (page, href)
