"""Colloquial spelling, the building energy rating in everyday words, and structural properties
outside Mabhas 19 (frozen before the implementation, 2026-12-16).

* A colloquial spelling of a printed word («آشپزخونه», «حموم», «ساختمون») is read as the
  printed word; the answer is exactly the certified value the formal question gets.
* «برچسب / رده / رتبه (بازده) انرژی ساختمان» with one rating letter A-D and no number is the
  building's energy rating (table 19-3-3): the answer is exactly the certified range the canonical
  question gets. Equipment labels and questions that give a number (the engine's reverse lookup)
  are never rewritten.
* A structural property that Mabhas 19 never mentions («مقاومت فشاری», «ظرفیت باربری»...) is
  answered as outside Mabhas 19 instead of thermal-resistance excerpts; a question that also asks
  a Mabhas 19 quantity is left to the engine.
"""

from __future__ import annotations

import pytest
from tests.unit.test_natural1 import _ask

from mabhas19.api import wording as W
from mabhas19.generation.contract import Answer

T19_3_3 = "m19-ed5-1404-main.t19-3-3"
T19_5_5 = "m19-ed5-1404-main.t19-5-5"


def _same_value(a: Answer, direct: str) -> None:
    """``a`` is exactly the certified answer of the formal question ``direct``."""
    assert a.response_type == "structured_value", (a.response_type, a.headline)
    assert not a.safety.get("provenance_violations")
    assert not a.safety.get("orchestration_rejected")
    expected = _ask(direct)
    assert expected.response_type == "structured_value"
    assert [(v.record_id, v.value) for v in a.values] == [
        (v.record_id, v.value) for v in expected.values
    ]


# ---------------------------------------------------------------- colloquial spelling


@pytest.mark.parametrize(
    ("question", "direct"),
    [
        (
            "آب گرم ظرفشویی آشپزخونه حداکثر چند درجه باشه؟",
            "حداکثر دمای آب گرم مصرفی ظرفشویی آشپزخانه چقدر است؟",
        ),
        (
            "دمای آب گرم دوش حموم حداکثر چند درجه است؟",
            "حداکثر دمای آب گرم مصرفی دوش و وان چقدر است؟",
        ),
    ],
)
def test_a_colloquial_place_gets_the_certified_value_of_the_printed_row(
    question: str, direct: str
) -> None:
    a = _ask(question)
    _same_value(a, direct)
    assert {v.dataset for v in a.values} == {T19_5_5}


def test_colloquial_spelling_is_read_as_the_printed_word_without_a_note() -> None:
    text, rules = W.rewrite("واسه ساختمونم تو آشپزخونه و حموم")
    assert "ساختمانم" in text
    assert "آشپزخانه" in text
    assert "حمام" in text
    assert all(not r.note for r in rules)  # spelling only: nothing to tell the user


def test_a_formal_question_is_not_rewritten() -> None:
    q = "حداکثر دمای آب گرم مصرفی ظرفشویی آشپزخانه چقدر است؟"
    assert W.rewrite(q) == (q, [])


# ---------------------------------------------------------------- building energy rating


@pytest.mark.parametrize(
    ("question", "code"),
    [
        ("برچسب بازده انرژی ساختمونم C شده، یعنی دقیقاً تو چه بازه‌ای هستیم؟", "C"),
        ("رده انرژی ساختمان ما B است؛ این یعنی چه محدوده‌ای؟", "B"),
        ("رتبه انرژی ساختمانمان D شده یعنی چی؟", "D"),
        ("ساختمون من برچسب انرژی A گرفته، بازه‌اش چیه؟", "A"),
    ],
)
def test_the_building_rating_in_everyday_words_gets_its_certified_range(
    question: str, code: str
) -> None:
    assert W.building_rating(question) == code
    a = _ask(question)
    _same_value(a, f"رده انرژی {code} چه بازه نسبت R دارد؟")
    assert {v.dataset for v in a.values} == {T19_3_3}


@pytest.mark.parametrize(
    "question",
    [
        "برچسب انرژی کولر گازی C یعنی چه؟",  # an appliance's label, not the building's
        "رده انرژی پکیج دیواری ساختمان باید B باشد؟",
        "نسبت R ساختمون ما شده ۰٫۸۵، چه رده‌ای می‌گیریم؟",  # a number: the engine's reverse
        "رده انرژی ساختمان A یا B بهتر است؟",  # two letters: not one rating
        "رده انرژی ساختمان چطور تعیین می‌شود؟",  # no letter
    ],
)
def test_other_rating_questions_are_not_read_as_one_building_rating(question: str) -> None:
    assert W.building_rating(question) is None


def test_a_rating_with_a_number_keeps_the_engines_reverse_lookup() -> None:
    a = _ask("نسبت R ساختمون ما شده ۰٫۸۵، چه رده‌ای می‌گیریم؟")
    assert a.response_type == "structured_value"
    assert [v.record_id for v in a.values] == ["main-t19-3-3-r01"]
    assert (a.safety.get("composite") or {}).get("kind") != "building_rating"


# ---------------------------------------------------------------- outside Mabhas 19


@pytest.mark.parametrize(
    ("question", "shown"),
    [
        ("مقاومت فشاری بتن سقف طبق مقررات چقدر باید باشه؟", "مقاومت فشاری"),
        ("ظرفیت باربری خاک زیر پی چقدر باید باشد؟", "ظرفیت باربری"),
        ("مقاومت کششی میلگرد دیوار برشی چنده؟", "مقاومت کششی"),
    ],
)
def test_a_structural_property_is_answered_as_outside_mabhas19(question: str, shown: str) -> None:
    hit = W.outside(question)
    assert hit is not None
    assert hit.shown == shown
    a = _ask(question)
    assert a.response_type == "out_of_scope"
    assert not a.values
    assert not a.excerpts
    assert not a.clarifications
    assert [r.outcome for r in a.refusals] == ["out_of_scope"]
    assert any(shown in n.text for n in a.notices)
    assert not a.safety.get("orchestration_rejected")


@pytest.mark.parametrize(
    "question",
    [
        "حداقل مقاومت حرارتی سقف مجاور فضای آزاد در اقلیم 3B چقدر است؟",
        "مقاومت حرارتی دیوار خارجی مجاور خاک در اقلیم 2A",
        "عایق حرارتی دیوار چه مقاومتی باید داشته باشد؟",
    ],
)
def test_thermal_resistance_is_never_outside_mabhas19(question: str) -> None:
    assert W.outside(question) is None
    a = _ask(question)
    assert a.response_type != "out_of_scope" or not a.safety.get("composite")


def test_a_question_that_also_asks_a_mabhas19_quantity_is_left_to_the_engine() -> None:
    q = "حداقل مقاومت حرارتی سقف مجاور فضای آزاد در اقلیم 3B و مقاومت فشاری بتن آن چقدر است؟"
    a = _ask(q)
    assert a.response_type != "out_of_scope"
