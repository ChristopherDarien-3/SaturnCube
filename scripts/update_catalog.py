"""Regenerate the registry table in docs/MODEL_CATALOG.md from the registry.

    python scripts/update_catalog.py           # rewrite docs/MODEL_CATALOG.md
    python scripts/update_catalog.py --check   # exit 1 if the catalog is out of date
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from saturncube._docs import splice  # noqa: E402

path = ROOT / "docs" / "MODEL_CATALOG.md"
old = path.read_text(encoding="utf-8")
new = splice(old)
if "--check" in sys.argv:
    if new != old:
        print("docs/MODEL_CATALOG.md is out of date; run: python scripts/update_catalog.py")
        sys.exit(1)
    print("docs/MODEL_CATALOG.md is up to date")
else:
    path.write_text(new, encoding="utf-8")
    print("docs/MODEL_CATALOG.md updated" if new != old else "docs/MODEL_CATALOG.md already up to date")
