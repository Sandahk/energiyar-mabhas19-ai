"""Multi-word certified city in the structured rescue (frozen before the code, 2026-12-14).

The engine refuses «حداقل مقاومت حرارتی بندر بوشهر» as an unknown 19-5-1 row and reports only the
words of the city that are not Mabhas 19 vocabulary («بندر»), so the rescue's equality check (the
reported words are all the words left besides the quantity) never lets the certified city lookup
run. Second qualification path: the words left are exactly one whole certified city (longest
whole-name match, from the certified catalogue) and every reported unknown word is a word of it;
then the existing rescue runs unchanged (certified city lookup, class as context, the printed
rows). Nothing else may remain; no value before every dimension is chosen; no city is written in
the code; U, SHGC + «پنجره», direct climate, Tabrizi wood, Isfahan and the Phase 3 guard are
unchanged.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest
from tests.unit.test_natural1 import _ask, _engine

from mabhas19.api import guard as G
from mabhas19.api import quantities as Q
from mabhas19.api.cities import catalogue
from mabhas19.api.server import added_question, clarify_request
from mabhas19.generation.contract import Answer
from mabhas19.retrieval.models import RetrievalResult
from mabhas19.retrieval.schema import APP02, APP03, APP07, MAIN

T19_5_1, T19_5_2, T19_3_2 = f"{MAIN}19-5-1", f"{MAIN}19-5-2", f"{MAIN}19-3-2"
CITY_TABLES = {APP02, T19_3_2}
R_TEMPLATES = ("حداقل مقاومت حرارتی {}", "حداقل مقاومت حرارتی {} چقدره؟")
ROOF = "سقف مجاور فضای آزاد"
SRC = Path(__file__).resolve().parents[2] / "src" / "mabhas19" / "api"


@cache
def _names() -> frozenset[str]:
    return frozenset(e.name for e in catalogue(_engine().store))


@cache
def _multi() -> tuple[str, ...]:
    """Every certified multi-word city (from the catalogue, never a list in the code)."""
    return tuple(sorted(n for n in _names() if len(n.split()) > 1))


@cache
def _class(city: str) -> str:
    """The city's certified class, as the direct climate question answers it."""
    a = _full(f"رده اقلیمی {city} چیست؟")
    codes = {v.value for v in a.values}
    assert a.response_type == "structured_value", city
    assert len(codes) == 1, city
    return codes.pop()


@cache
def _full(question: str) -> Answer:
    return _engine().ask(question)[0]


def _raw(question: str) -> tuple[Answer, RetrievalResult]:
    return _engine()._run(question, "x" * 32)


def _element_rows() -> list[str]:
    request = Q.analyse("حداقل مقاومت حرارتی")
    assert request is not None
    return list(request.quantity.rows(_engine().store))


def _option(a: Answer, label: str) -> Answer:
    c = a.clarifications[0]
    text = next(o.text for o in c.options if o.label == label)
    raw = {"parent": "0" * 32, "field": c.field, "kind": "option", "text": text}
    follow = clarify_request(raw, _names())
    assert follow is not None
    return _ask(added_question(a.question, follow), follow_up=follow, base=a.question)


def _ctx(a: Answer) -> set[str]:
    return {v.value for v in a.context}


def _not_rescued(a: Answer) -> None:
    assert not a.context, a.headline
    assert (a.safety.get("composite") or {}).get("kind") != "rescue", a.headline


# ---------------------------------------------------------------- the catalogue drives the rule


def test_the_catalogue_has_multi_word_cities() -> None:
    assert len(_multi()) >= 1


def _literals(path: Path) -> str:
    """The string literals of a module's code (comments and docstrings are not rules)."""
    tree = ast.parse(path.read_text("utf-8"))
    docs = {
        id(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
    }
    return " ".join(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    )


def test_no_city_name_is_written_in_the_runtime_code() -> None:
    code = _literals(SRC / "orchestration.py") + _literals(SRC / "guard.py")
    assert [n for n in _multi() if n in code] == []


# ---------------------------------------------------------------- every multi-word city x R


@pytest.mark.parametrize("template", R_TEMPLATES)
def test_every_multi_word_city_asks_for_the_printed_19_5_1_element(template: str) -> None:
    bad = []
    for city in _multi():
        q = template.format(city)
        a = _full(q)
        c = a.clarifications[0] if a.clarifications else None
        good = (
            a.response_type == "clarification"
            and c is not None
            and (c.dataset, c.field) == (T19_5_1, "element")
            and [o.label for o in c.options] == _element_rows()
            and not a.values  # no value before the element is chosen
            and _ctx(a) == {_class(city)}  # the certified class, as context only
            and {v.dataset for v in a.context} <= CITY_TABLES
            and a.safety.get("provenance_violations") == []
            and (a.safety.get("composite") or {}).get("kind") == "rescue"
        )
        if not good:
            bad.append((q, a.response_type, a.headline[:60]))
    assert bad == []


@pytest.mark.parametrize("template", R_TEMPLATES)
def test_the_guard_is_not_what_rescues_them(template: str) -> None:
    """The guard marks an answer only where the engine's own reading is a violation; the rescued
    answer itself is never one."""
    store = _engine().store
    for city in _multi():
        q = template.format(city)
        raw, result = _raw(q)
        a = _full(q)
        assert bool(a.safety.get("quantity_guard")) == bool(G.violation(store, q, raw, result)), q
        assert G.violation(store, q, a, None) is None, q


@pytest.mark.parametrize("template", R_TEMPLATES)
def test_choosing_the_element_gives_the_direct_climate_value(template: str) -> None:
    for city in _multi():
        first = _full(template.format(city))
        final = _option(first, ROOF)
        assert final.response_type == "structured_value", (city, final.headline)
        assert final.safety.get("provenance_violations") == []
        direct = _ask(f"حداقل مقاومت حرارتی {ROOF} در اقلیم {_class(city)}")
        assert direct.values
        got = [(v.record_id, v.value, v.source.label if v.source else None) for v in final.values]
        want = [(v.record_id, v.value, v.source.label if v.source else None) for v in direct.values]
        assert got == want, city


# ---------------------------------------------------------------- controls (unchanged)


@pytest.mark.parametrize(
    "question",
    [
        "حداقل مقاومت حرارتی بندر",  # a word of a city, not a city
        "حداقل مقاومت حرارتی بندر انزلی",  # not in the certified catalogue
    ],
)
def test_bare_or_unlisted_city_keeps_the_engine_refusal(question: str) -> None:
    a = _full(question)
    assert a.response_type == "refusal"
    assert [r.outcome for r in a.refusals] == ["unknown_entity"]
    _not_rescued(a)


def test_a_city_and_another_unresolved_word_keep_the_engine_answer() -> None:
    for city in _multi():
        a = _full(f"حداقل مقاومت حرارتی {city} نما")
        assert not a.values, city
        _not_rescued(a)
    a = _full("حداقل مقاومت حرارتی بندر بوشهر نما")
    assert [r.outcome for r in a.refusals] == ["unknown_entity"]


def test_wall_and_a_city_are_not_rescued_but_ask_for_the_wall_row() -> None:
    # since the wall family (2026-12-15, test_wall_floor_families): the printed wall rows only
    a = _full("حداقل مقاومت حرارتی دیوار در بندر بوشهر")
    assert a.response_type == "clarification"
    assert (a.safety.get("composite") or {}).get("kind") == "row_group"
    assert all(o.label.startswith("دیوار خارجی") for o in a.clarifications[0].options)
    assert not a.values
    _not_rescued(a)


def test_direct_climate_questions_still_answer_the_climate() -> None:
    for city in _multi():
        a = _full(f"رده اقلیمی {city} چیست؟")
        assert a.response_type == "structured_value", city
        assert {v.dataset for v in a.values} <= CITY_TABLES
        assert not a.safety.get("quantity_guard")


def test_tabrizi_wood_keeps_its_appendix_7_value() -> None:
    a = _full("ضریب هدایت حرارتی چوب تبریزی چقدره؟")
    assert [(v.dataset, v.value) for v in a.values] == [(APP07, "۰٫۱۲")]
    assert not a.safety.get("quantity_guard")


def test_isfahan_still_shows_both_classes_and_chooses_none() -> None:
    a = _full("حداقل مقاومت حرارتی اصفهان")
    assert a.response_type == "clarification"
    assert (a.clarifications[0].dataset, a.clarifications[0].field) == (T19_5_1, "element")
    assert _ctx(a) == {"3B", "4B"}
    out = _option(a, ROOF)
    assert out.response_type == "clarification"
    assert not out.values
    assert [o.label for o in out.clarifications[0].options] == ["3B", "4B"]


# ---------------------------------------------------------------- existing behaviour pinned


def test_r_symbol_u_shgc_and_energy_limit_for_multi_word_cities_are_unchanged() -> None:
    for city in _multi():
        code = _class(city)
        r = _full(f"حداقل R در {city}")
        assert (r.clarifications[0].dataset, r.clarifications[0].field) == (T19_5_1, "element")
        assert _ctx(r) == {code}
        assert not r.values
        u = _full(f"حداکثر U-Value در {city}")  # the approved transparent/opaque refusal
        assert u.response_type == "refusal"
        assert not u.values
        assert [(x.outcome, x.dataset) for x in u.refusals] == [("missing_row", T19_5_2)]
        assert _ctx(u) == {code}
        s = _full(f"حداکثر SHGC در {city}")
        assert (s.clarifications[0].dataset, s.clarifications[0].field) == (T19_5_2, "component")
        assert _ctx(s) == {code}
        assert not s.values
        w = _full(f"حداکثر SHGC پنجره در {city}")  # the row group first; the city is carried
        assert w.response_type == "clarification"
        assert not w.values
        assert not w.context
        assert (w.safety.get("composite") or {}).get("kind") == "row_group"
        e = _full(f"حد مجاز مصرف انرژی {city}")
        assert e.response_type == "refusal"
        assert not e.values
        assert [x.dataset for x in e.refusals][:1] == [APP03]
        assert _ctx(e) == {code}
