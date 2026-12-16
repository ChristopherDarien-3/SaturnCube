"""MkDocs hook: make the documentation's code fences renderable.

The pages carry extra words on the opening fence line for the test harness (tests/_docrun.py): `no-run`, `exit=N`, `file=NAME`
and `text output`. GitHub ignores them, but the site generator would print the fence as plain text. This hook rewrites them:
`file=NAME` becomes a code-block title, and the harness-only words are dropped.
"""
import re

FENCE = re.compile(r"^(?P<ticks>`{3,})(?P<lang>[\w+-]+)(?P<rest>[ \t]+[^\n`]*)?$", re.M)


def _rewrite(match):
    lang, rest = match.group("lang"), (match.group("rest") or "").split()
    title = next((t[5:] for t in rest if t.startswith("file=")), None)
    attrs = ' title="%s"' % title if title else ""
    return "%s%s%s" % (match.group("ticks"), lang, attrs)


def on_page_markdown(markdown, page=None, config=None, files=None):
    return FENCE.sub(_rewrite, markdown)
