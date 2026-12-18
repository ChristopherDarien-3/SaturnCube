"""Regenerate docs/API.md from the public names and their docstrings.

    python scripts/make_api_docs.py           # rewrite docs/API.md
    python scripts/make_api_docs.py --check   # exit 1 if docs/API.md is out of date
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from saturncube._docs import api_markdown  # noqa: E402

path = ROOT / "docs" / "API.md"
text = api_markdown()
if "--check" in sys.argv:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        print("docs/API.md is out of date; run: python scripts/make_api_docs.py")
        sys.exit(1)
    print("docs/API.md is up to date")
else:
    path.write_text(text, encoding="utf-8")
    print("docs/API.md written (%d lines)" % len(text.splitlines()))
