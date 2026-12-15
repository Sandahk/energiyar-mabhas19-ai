"""Wall and floor families of table 19-5-1 (frozen before the implementation).

«دیوار» and «کف» are everyday words for the printed 19-5-1 rows that begin with «دیوار خارجی» and
«کف». The engine already asks which row when nothing else is in the question; with a city (or
a plural it does not match) it refuses, because its check of each option re-asks the question
with the city still unread. A reviewed family then offers exactly those printed rows, only for
the minimum R (never another quantity or table), only when nothing is left besides the family
word, the words of the rows' shared printed prefix, a printed climate code and at most one whole
certified city. After a row is chosen the existing path runs unchanged (row choice, certified
city lookup, conflict question).
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest
from tests.unit.test_family_flows import _certified, _option
from tests.unit.test_natural1 import _ask

from mabhas19.api import wording as W
from mabhas19.api.cities import catalogue
from mabhas19.core.paths import CURATED_DIR
from mabhas19.generation import options as O
from mabhas19.generation.contract import Answer
from mabhas19.retrieval.schema import MAIN
from mabhas19.retrieval.structured import StructuredStore

T19_5_1 = f"{MAIN}19-5-1"
PREFIX = {"wall": "دیوار خارجی", "floor": "کف"}
WORD = {"wall": "دیوار", "floor": "کف"}
CITIES = {
    "تهران": "3B",
    "تبریز": "4B",
    "بندر بوشهر": "1B",
    "پارس آباد مغان": "3B",
    "خرم آباد": "3A",
}
SRC = Path(__file__).resolve().parents[2] / "src" / "mabhas19" / "api"


@cache
def _store() -> StructuredStore:
    return StructuredStore(CURATED_DIR)


def _rows(name: str) -> tuple[str, ...]:
    """The printed 19-5-1 rows whose label begins with the family's printed prefix."""
    printed = O.printed_options(_store(), T19_5_1, "element")
    return tuple(
        r for r in printed if r.split()[: len(PREFIX[name].split())] == PREFIX[name].split()
    )


def _kind(a: Answer) -> str | None:
    return (a.safety.get("composite") or {}).get("kind")


def _family_clarification(a: Answer, name: str) -> None:
    assert a.response_type == "clarification", a.headline
    c = a.clarifications[0]
    assert (c.dataset, c.field) == (T19_5_1, "element")
    assert [o.label for o in c.options] == list(_rows(name))
    assert not a.values
    assert a.safety.get("provenance_violations") == []
    assert _kind(a) == "row_group"


# ---------------------------------------------------------------- the reviewed families


@pytest.mark.parametrize("name", ["wall", "floor"])
def test_family_rows_are_exactly_the_printed_rows_with_its_prefix(name: str) -> None:
    fam = next(f for f in W.FAMILIES if f.name == name)
    assert fam.rows == _rows(name)
    assert len(fam.rows) == 3
    assert (fam.dataset, fam.field, fam.quantity) == (T19_5_1, "element", "r_value")


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("حداقل مقاومت حرارتی دیوار در تهران", "wall"),
        ("حداقل مقاومت حرارتی دیوارها", "wall"),
        ("حداقل مقاومت حرارتی کف در تبریز", "floor"),
        ("حداقل مقاومت حرارتی کف‌ها در اقلیم 4B", "floor"),
    ],
)
def test_the_family_word_with_the_minimum_r_names_the_family(question: str, name: str) -> None:
    fam = W.family(question)
    assert fam is not None
    assert fam.name == name


def test_no_city_name_in_the_family_rules() -> None:
    names = {e.key for e in catalogue(_store())}
    tree = ast.parse((SRC / "wording.py").read_text(encoding="utf-8"))
    literals = [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    words = {O.label_key(w) for s in literals for w in s.replace("|", " ").split()}
    assert not names & words


# ---------------------------------------------------------------- city -> family -> value


@pytest.mark.parametrize("name", ["wall", "floor"])
@pytest.mark.parametrize("city", list(CITIES))
def test_family_and_city_ask_for_the_row_then_give_the_certified_value(
    name: str, city: str
) -> None:
    a = _ask(f"حداقل مقاومت حرارتی {WORD[name]} در {city}")
    _family_clarification(a, name)
    row = _rows(name)[0]
    final = _option(a, row)
    code = CITIES[city]
    _certified(final, row, f"حداقل مقاومت حرارتی {row} در اقلیم {code}")
    assert {v.value for v in final.context} == {code}


@pytest.mark.parametrize("name", ["wall", "floor"])
def test_every_row_of_the_family_leads_to_its_own_certified_value(name: str) -> None:
    a = _ask(f"حداقل مقاومت حرارتی {WORD[name]} در تهران")
    for row in _rows(name):
        final = _option(a, row)
        _certified(final, row, f"حداقل مقاومت حرارتی {row} در اقلیم 3B")


@pytest.mark.parametrize("name", ["wall", "floor"])
def test_a_city_with_two_printed_classes_still_asks(name: str) -> None:
    a = _ask(f"حداقل مقاومت حرارتی {WORD[name]} در اصفهان")
    _family_clarification(a, name)
    b = _option(a, _rows(name)[0])
    assert b.response_type == "clarification"
    assert [o.label for o in b.clarifications[0].options] == ["3B", "4B"]
    assert not b.values


@pytest.mark.parametrize(
    ("question", "name"), [("حداقل مقاومت حرارتی دیوارها در اقلیم 4B", "wall")]
)
def test_a_plural_with_a_climate_code_asks_then_gives_the_value(question: str, name: str) -> None:
    a = _ask(question)
    _family_clarification(a, name)
    row = _rows(name)[2]
    _certified(_option(a, row), row, f"حداقل مقاومت حرارتی {row} در اقلیم 4B")


def test_the_printed_prefix_word_may_be_written() -> None:
    _family_clarification(_ask("حداقل مقاومت حرارتی دیوار خارجی در تبریز"), "wall")


# ---------------------------------------------------------------- unchanged answers


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("حداقل مقاومت حرارتی دیوار چقدره؟", "wall"),
        ("حداقل مقاومت حرارتی کف در اقلیم 4B", "floor"),
        ("حداقل مقاومت حرارتی کف‌ها", "floor"),
    ],
)
def test_the_engines_own_row_question_is_kept(question: str, name: str) -> None:
    a = _ask(question)
    assert a.response_type == "clarification"
    assert sorted(o.label for o in a.clarifications[0].options) == sorted(_rows(name))
    assert _kind(a) is None  # the engine's answer, not the family's


@pytest.mark.parametrize(
    "question",
    [
        "حداقل مقاومت حرارتی دیوار مشترک با ساختمان همسایه در اقلیم 3A",  # not a printed row
        "حداقل مقاومت حرارتی دیوار داخلی در تهران",  # not a printed row
        "حداقل مقاومت حرارتی دیوار بیرونی در اقلیم 4B",  # an unprinted word is never mapped
        "حداقل مقاومت حرارتی دیوار در لواسان",  # not a certified city
        "حداقل مقاومت حرارتی دیوار در تهران و تبریز",  # two cities
        "حداقل مقاومت حرارتی دیوار و سقف در تهران",  # two elements
        "حداقل مقاومت حرارتی کف طبقه اول روی پیلوت در اقلیم 3B",  # more than the family
        "مجموع حداقل R دیوار رو به فضای باز و سقف رو به فضای آزاد تو اقلیم 0B چند میشه؟",
        "حداکثر U-Value دیوار در تهران",  # another quantity: never the R rows
        "حداکثر U-Value کف در تهران",
        "حداکثر SHGC دیوار در کیش",
        "ضریب هدایت حرارتی دیوار چقدره؟",
        "حداقل مقاومت حرارتی در در تهران",  # «در» is not a family
    ],
)
def test_no_family_clarification_when_the_question_says_more_or_else(question: str) -> None:
    a = _ask(question)
    assert _kind(a) != "row_group", a.headline
    assert not a.values


def test_a_named_printed_row_is_answered_directly() -> None:
    a = _ask("حداقل مقاومت حرارتی دیوار مجاور خاک در اقلیم 4B")
    assert a.response_type == "structured_value"
    assert [v.row_label for v in a.values] == ["دیوار خارجی مجاور خاک"]


@pytest.mark.parametrize(
    "question",
    ["حداقل مقاومت حرارتی سقف بیرونی در اقلیم 4B", "حداقل مقاومت حرارتی بام در بندر بوشهر"],
)
def test_the_roof_family_is_unchanged(question: str) -> None:
    a = _ask(question)
    assert _kind(a) == "row_group"
    assert [o.label for o in a.clarifications[0].options] == [
        "سقف مجاور فضای آزاد",
        "سقف مجاور فضای نیمه باز کنترل نشده",
    ]
