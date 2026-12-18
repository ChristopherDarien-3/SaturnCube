import pathlib

import pytest

import saturncube as sc
from saturncube import _docs
from saturncube.base import REGISTRY

CATALOG = pathlib.Path(__file__).resolve().parent.parent / "docs" / "MODEL_CATALOG.md"
API = pathlib.Path(__file__).resolve().parent.parent / "docs" / "API.md"


def test_api_reference_matches_the_public_docstrings():
    if not API.exists():
        pytest.skip("docs/API.md is not shipped with this checkout")
    assert API.read_text(encoding="utf-8") == _docs.api_markdown(), "the API reference is out of date: run `python scripts/make_api_docs.py`"


def test_catalog_registry_block_matches_the_registry():
    if not CATALOG.exists():
        pytest.skip("docs/MODEL_CATALOG.md is not shipped with this checkout")
    text = CATALOG.read_text(encoding="utf-8")
    assert _docs.START in text and _docs.END in text, "the catalog lost its registry-table markers"
    assert _docs.splice(text) == text, "the catalog is out of date: run `python scripts/update_catalog.py`"


def test_every_registered_class_has_its_own_docstring():
    # an inherited docstring would silently describe the wrong thing in the generated table
    bare = [n for n, c in REGISTRY.items() if not (c.__dict__.get("__doc__") or "").strip()]
    assert not bare, bare


def test_unit_tests_runner_is_hidden_but_still_creatable():
    assert "unit_tests" not in sc.available()
    assert "unit_tests" not in sc.available("verification")
    assert "unit_tests" in sc.available(include_hidden=True)
    assert sc.create("unit_tests", function=lambda x: x, cases=[((1,), 1)]) is not None


def test_generated_table_lists_every_visible_entry_once():
    md = _docs.registry_markdown()
    rows = [line for line in md.splitlines() if line.startswith("| `")]
    names = [line.split("`")[1] for line in rows]
    assert sorted(names) == sc.available() and len(set(names)) == len(names)
    assert f"{len(names)} registered entries" in md


def test_support_tiers_partition_the_registry():
    from saturncube.base import TIERS
    counts = {t: sc.available(tier=t) for t in TIERS}
    assert all(counts.values()) and sum(len(v) for v in counts.values()) == len(sc.available())  # exactly one tier each
    assert sc.tier_of("gru") == "core" and sc.tier_of("ppo") == "research" and sc.tier_of("datalog") == "extensions"
    assert sc.tier_of("fa") == "research"                    # an experimental learning rule inside a core family
    with pytest.raises(ValueError, match="tier must be"):
        sc.available(tier="nope")


def test_kinds_are_assigned_and_descriptions_are_not_empty():
    for n in sc.available():
        cls = REGISTRY[n]
        assert _docs.kind_of(cls) in {"model", "classical", "wrapper", "agent", "tool"}
        assert _docs.summary_of(cls), n
