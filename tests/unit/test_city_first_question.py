"""A city written in the first question answers the engine's climate question (frozen first).

«پنجره ثابت در تهران چه U-value ای باید داشته باشه؟» names the printed row and the city, yet
the engine asks for the climate: the written city was carried only after a row choice. When the
engine's own answer is that climate question and the question names exactly one certified city
(and no climate code), the existing certified city lookup now runs at once (``city_flow``: one
printed class -> the value with the class as context; two -> both offered, none chosen). Nothing
else changes: an unlisted city, two cities, a written code, other questions.
"""

from __future__ import annotations

import pytest
from tests.unit.test_natural1 import _ask

from mabhas19.generation.contract import Answer
from mabhas19.retrieval.schema import APP02, MAIN

CITY_TABLES = {APP02, f"{MAIN}19-3-2"}
U_FIXED = "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – ثابت"
U_DOOR = "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – در ورودی"
SKY_SHGC = "نورگیر سقفی – حداکثر ضریب بهره خورشیدی SHGC"


def _carried(a: Answer, row: str, direct: str, code: str) -> None:
    """The certified value of ``row`` the direct climate question gets, with the class as
    context from the city tables."""
    assert a.response_type == "structured_value", a.headline
    assert a.safety.get("provenance_violations") == []
    assert [v.row_label for v in a.values] == [row]
    expected = _ask(direct)
    assert [(v.record_id, v.value) for v in a.values] == [
        (v.record_id, v.value) for v in expected.values
    ]
    assert {v.value for v in a.context} == {code}
    assert {v.dataset for v in a.context} <= CITY_TABLES


@pytest.mark.parametrize(
    ("question", "row", "code"),
    [
        ("پنجره ثابت در تهران چه U-value ای باید داشته باشه؟", U_FIXED, "3B"),
        ("حداکثر U-Value پنجره ثابت در تهران", U_FIXED, "3B"),
        ("حداکثر SHGC نورگیر سقفی در کیش", SKY_SHGC, "0B"),
    ],
)
def test_a_window_row_and_a_city_give_the_value(question: str, row: str, code: str) -> None:
    _carried(_ask(question), row, f"{row} در اقلیم {code}", code)


def test_a_city_lookup_ending_in_a_refusal_keeps_the_climate_question() -> None:
    # deviation (2026-12-15): the engine leaves the city unresolved beside the code for
    # «در ورودی در <city>» («... در مشهد در اقلیم 3B» is refused too), so the first question
    # keeps the engine's climate question unchanged instead of a refusal
    a = _ask("حداکثر U-Value در ورودی در مشهد")
    assert a.response_type == "clarification"
    assert a.clarifications[0].field == "climate_class"
    assert not a.values
    assert not a.context
    assert _ask(f"{U_DOOR} در اقلیم 3B").values  # the printed value is still one choice away


@pytest.mark.parametrize(
    ("question", "row", "code"),
    [
        ("حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز", "دیوار خارجی مجاور خاک", "4B"),
        ("حداقل مقاومت حرارتی سقف مجاور فضای آزاد در بندر بوشهر", "سقف مجاور فضای آزاد", "1B"),
        (
            "حداقل مقاومت حرارتی درهای غیرنورگذر لولادار در پارس آباد مغان",
            "درهای غیرنورگذر لولادار",
            "3B",
        ),
    ],
)
def test_an_opaque_row_and_a_city_give_the_value(question: str, row: str, code: str) -> None:
    _carried(_ask(question), row, f"حداقل مقاومت حرارتی {row} در اقلیم {code}", code)


def test_a_city_with_two_printed_classes_offers_both() -> None:
    a = _ask("حداکثر U-Value پنجره ثابت در اصفهان")
    assert a.response_type == "clarification"
    assert [o.label for o in a.clarifications[0].options] == ["3B", "4B"]
    assert not a.values
    assert {v.value for v in a.context} == {"3B", "4B"}


@pytest.mark.parametrize(
    "question",
    [
        "حداکثر U-Value پنجره ثابت در لواسان",  # not a certified city
        "حداکثر U-Value پنجره ثابت در تهران و تبریز",  # two cities
    ],
)
def test_no_city_lookup_without_exactly_one_certified_city(question: str) -> None:
    a = _ask(question)
    assert a.response_type == "clarification"
    assert a.clarifications[0].field == "climate_class"
    assert not a.values
    assert not a.context


def test_a_written_climate_code_is_kept_as_written() -> None:
    a = _ask("حداکثر U-Value پنجره ثابت در تهران در اقلیم 4B")
    assert a.response_type == "structured_value"
    expected = _ask(f"{U_FIXED} در اقلیم 4B")
    assert [(v.record_id, v.value) for v in a.values] == [
        (v.record_id, v.value) for v in expected.values
    ]
    assert not a.context  # no city lookup


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("حداکثر شدت مصرف انرژی مجاز بیمارستان در تهران", "structured_value"),
        ("رده اقلیمی تهران چیست؟", "structured_value"),
        ("ضریب هدایت حرارتی چوب تبریزی چقدره؟", "structured_value"),
    ],
)
def test_other_questions_with_a_place_are_unchanged(question: str, kind: str) -> None:
    a = _ask(question)
    assert a.response_type == kind
    assert (a.safety.get("composite") or {}).get("city") is None
