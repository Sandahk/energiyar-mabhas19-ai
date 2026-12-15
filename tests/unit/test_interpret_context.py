"""The context package of the interpretation layer (phase 1): only curated sources, every item
with its source id, no value cell, no merged row, conflicts kept, bounded and reproducible."""

from __future__ import annotations

import json
import re
from functools import cache
from typing import Any

import pytest
import yaml
from tests.unit.test_natural1 import _engine

from mabhas19.interpret import context as C
from mabhas19.interpret.catalogue import Catalogue
from mabhas19.interpret.shadow import load_set

MESSAGES = (
    "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟",
    "عایق دیوار تو تبریز چقدر باید باشه",
    "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در پارس آباد مغان",
    "ضریب هدایت حرارتی پشم سنگ",
    "ضريب هدايت حرارتي پشم شيشه چقدره؟",  # a truncated package: still within the cap
    "حد مجاز مصرف انرژی بیمارستان در اصفهان",
    "بازده بویلر چگالشی چقدر باید باشه",
    "قیمت شیشه دوجداره چنده؟",
    "برای کیش چی؟",
)
ROW_KEYS = {"ref", "label", "records", "anchor", "group", "issues"}


@cache
def _cat() -> Catalogue:
    return Catalogue.from_store(_engine().store)


def _pkg(message: str, arm: C.Arm = "combined", state: dict[str, str] | None = None) -> C.Package:
    return C.build(message, state or {}, _cat(), arm, _engine().retriever)


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def test_the_schema_arm_has_no_package() -> None:
    assert _pkg(MESSAGES[0], "schema") is C.EMPTY
    assert C.EMPTY.data == {}


@pytest.mark.parametrize("message", MESSAGES)
@pytest.mark.parametrize("arm", ["structured", "combined", "prose"])
def test_every_item_carries_its_source_and_no_value(message: str, arm: C.Arm) -> None:
    p = _pkg(message, arm)
    d = p.data
    assert d["context_version"] == C.CONTEXT_VERSION
    for q in d.get("quantities", []):
        assert q["source"] == f"quantity:{q['id']}"
    for t in d.get("tables", []):
        assert t["source"] == f"schema:{t['dataset']}"
    for f in d.get("families", []):
        assert f["source"] == f"family:{f['id']}"
    for r in d.get("rows", []):
        assert set(r) <= ROW_KEYS
        assert r["records"]
    for c in d.get("cities", []):
        assert set(c) == {"name", "records"}  # never a climate class
        assert c["records"]
        assert not re.search(r"\b[0-5][ABC]\b", json.dumps(c, ensure_ascii=False))
    for s in d.get("snippets", []):
        assert s["chunk"]
        assert s["blocks"]
    # no value cell, threshold, climate class or answer can be carried (record ids only)
    assert not _keys(d) & {"value", "printed", "values", "climate", "class", "answer", "limit"}


@pytest.mark.parametrize("message", MESSAGES)
def test_rows_are_printed_rows_and_never_merged(message: str) -> None:
    p = _pkg(message)
    seen: set[tuple[str, str]] = set()
    by_ref = {t["ref"]: t["dataset"] for t in p.data.get("tables", [])}
    for r in p.data.get("rows", []):
        dataset = by_ref[r["ref"].split(".")[0]]
        printed = [row.label for row in _cat().tables[dataset].rows]
        assert r["label"] in printed
        if dataset != "m19-ed5-1404-app07.material_thermal_properties":  # one entry per record
            assert (dataset, r["label"]) not in seen
        seen.add((dataset, r["label"]))
        assert p.rows[r["ref"]] == (dataset, r["label"])


@pytest.mark.parametrize("message", MESSAGES)
def test_the_package_is_bounded_and_reproducible(message: str) -> None:
    p = _pkg(message)
    assert len(p.data.get("quantities", [])) <= C.MAX_QUANTITIES
    assert len(p.data.get("tables", [])) <= C.MAX_TABLES
    assert len(p.data.get("rows", [])) <= C.MAX_ROWS
    assert len(p.data.get("cities", [])) <= C.MAX_CITIES
    assert len(p.data.get("snippets", [])) <= C.MAX_SNIPPETS
    assert p.chars <= C.MAX_CHARS
    assert _pkg(message).sha256 == p.sha256


def test_a_source_conflict_is_kept_as_separate_records() -> None:
    p = _pkg("حد مجاز مصرف انرژی بیمارستان در اصفهان")
    (isfahan,) = p.data["cities"]
    assert len({r["dataset"] for r in isfahan["records"]}) == 2  # Appendix 2 and table 19-3-2


def test_the_state_stays_in_context() -> None:
    p = _pkg("برای کیش چی؟", state={"quantity": "r_value", "city": "تبریز"})
    assert p.data["state"] == {"city": "تبریز", "quantity": "r_value"}
    assert p.city_names() == ["کیش", "تبریز"]
    assert p.quantity_ids()[0] == "r_value"


def test_the_family_variants_point_at_their_printed_rows() -> None:
    p = _pkg(MESSAGES[0])
    fam = next(f for f in p.data["families"] if f["id"] == "window_u")
    assert {v["id"]: p.rows[v["row"]][1] for v in fam["variants"]} == {
        "fixed": "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – ثابت",
        "operable": "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – متحرک",
    }


def test_a_named_row_is_anchored_and_its_siblings_are_not_chosen() -> None:
    p = _pkg("حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز")
    anchors = {r["label"]: r["anchor"] for r in p.data["rows"]}
    assert anchors["دیوار خارجی مجاور خاک"] == "exact"
    assert anchors["دیوار خارجی مجاور فضای باز"] == "head_only"


def _prose(message: str, arm: C.Arm) -> list[dict[str, Any]]:
    return list(_pkg(message, arm).data["snippets"])


def test_prose_only_when_the_catalogue_anchors_nothing() -> None:
    anchored = "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟"
    assert _prose(anchored, "combined") == []
    assert _prose(anchored, "structured") == []
    assert _prose(anchored, "prose")  # option B always retrieves text
    loose = "ساختمان نزدیک به صفر انرژی یعنی چه؟"
    assert not _pkg(loose, "combined").quantity_ids()
    assert _prose(loose, "combined")
    assert _prose(loose, "structured") == []


def test_a_gold_city_key_reads_as_the_printed_name(tmp_path: Any) -> None:
    gold = dict.fromkeys(("quantity", "climate", "family", "variant", "row"))
    gold |= {"intent": "value_lookup", "city": "تربتحیدریه"}
    case = {"id": "X1", "stratum": "control", "turns": [{"text": "تربت حیدریه", "gold": gold}]}
    path = tmp_path / "set.yaml"
    path.write_text(yaml.safe_dump({"cases": [case]}, allow_unicode=True), "utf-8")
    (loaded,) = load_set(path, _cat())
    assert loaded.turns[0].gold["city"] == "تربت حیدریه"
