"""Run the code in documentation pages and write what it printed into the ```text output blocks that follow it.

    python scripts/fill_outputs.py docs/tutorials/01-first-network.md [more pages]     # rewrite the pages in place
    python scripts/fill_outputs.py --check docs/tutorials/*.md                         # run only; exit 1 if any block fails

The numbers shown in the pages therefore come from a real run (seeded, CPU) and are not typed by hand. They can differ
slightly on another platform or PyTorch version; the pages say so.
"""
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import _docrun  # noqa: E402

check = "--check" in sys.argv
pages = [a for a in sys.argv[1:] if not a.startswith("--")]
failed = 0
for page in pages:
    path = pathlib.Path(page)
    text = path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            results = _docrun.run(text, tmp)
        except AssertionError as e:
            print("FAILED", page, "\n", e)
            failed += 1
            continue
    if not check:
        new = _docrun.fill_outputs(text, results, {tmp: "/path/to/project", tmp.replace("\\", "/"): "/path/to/project"})
        if new != text:
            path.write_text(new, encoding="utf-8")
        print("ran", page, "(outputs updated)" if new != text else "(outputs unchanged)")
    else:
        print("ran", page)
sys.exit(1 if failed else 0)
