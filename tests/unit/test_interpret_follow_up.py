"""Follow-up turns of the conversation state (phase 1): a follow-up is read against the slots
already validated, and a value the user replaces is never kept in use (fail closed: the system
asks rather than answer with the old row / variant / family). Wordings are not from the frozen
shadow set."""

from __future__ import annotations

from functools import cache
from typing import Any

from tests.unit.test_natural1 import _engine

from mabhas19.interpret import context as C
from mabhas19.interpret import deterministic as D
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Catalogue
from mabhas19.interpret.state import ConversationState, apply
from mabhas19.interpret.validate import validate

U_FIXED = "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – ثابت"
U_OPERABLE = "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – متحرک"


@cache
def _cat() -> Catalogue:
    return Catalogue.from_store(_engine().store)


def _turns(*texts: str, ai: list[dict[str, Any] | None] | None = None) -> ConversationState:
    """Each text through context -> validator -> state; ``ai``: the AI output per turn."""
    state = ConversationState()
    for i, text in enumerate(texts):
        prev = state.engine_slots()
        pkg = C.build(text, prev, _cat(), "structured")
        out = (ai or [None] * len(texts))[i]
        if out is not None and "rows" in out:  # a row given by label: its ref in this package
            out = dict(out)
            out["rows"] = [
                {"ref": next(r for r, (_, lab) in pkg.rows.items() if lab == x["label"]),
                 "span": x["span"]}
                for x in out["rows"]
            ]  # fmt: skip
        parsed = S.parse(_full(out, text)) if out is not None else None
        reading = validate(text, parsed, D.read(text, _cat(), prev), _cat(), pkg, prev)
        state = apply(state, reading)
    return state


def _full(out: dict[str, Any], text: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "intent": "value_lookup",
        "quantity": None,
        "city": None,
        "climate": None,
        "family": None,
        "modifiers": [],
        "numbers": [],
        "unresolved_text": [],
        "refers_to_previous": True,
        "rows": [],
    }
    base.update(out)
    return base


def test_a_follow_up_row_is_read_against_the_carried_quantity() -> None:
    s = _turns("حد مجاز مصرف انرژی کتابخانه در کرمان", "برای مهد کودک چطور؟")
    assert s.engine_slots()["quantity"] == "eui"
    assert s.engine_slots()["row"] == "مهد کودک"
    assert s.engine_slots()["city"] == "کرمان"


def test_a_new_row_the_reader_cannot_resolve_never_keeps_the_old_one() -> None:
    # «بیمارستانی» names hospitals loosely: the old row («کتابخانه») must not stay in use
    s = _turns("حد مجاز مصرف انرژی کتابخانه در کرمان", "و برای فضاهای بیمارستانی؟")
    assert s.engine_slots().get("row") != "کتابخانه"


def test_a_follow_up_row_head_only_drops_the_carried_row() -> None:
    s = _turns("حداقل یکنواختی نور مصنوعی پارکینگ", "کلاس ها چی؟")
    assert s.engine_slots().get("row") != "پارکینگ"


def test_a_follow_up_variant_is_read_against_the_carried_family() -> None:
    s = _turns("حداکثر ضریب انتقال حرارتی پنجره ثابت در یزد", "اگه متحرک باشه چی؟")
    slots = s.engine_slots()
    assert slots["family"] == "window_u"
    assert slots["variant"] == "operable"
    assert slots.get("row") != U_FIXED


def test_a_follow_up_family_word_of_the_carried_quantity_replaces_the_family() -> None:
    s = _turns("حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در اراک", "کف چی؟")
    slots = s.engine_slots()
    assert slots["quantity"] == "r_value"
    assert slots["family"] == "floor"
    assert "variant" not in slots  # the wall's soil variant / row belong to the wall
    assert slots.get("row") != "دیوار خارجی مجاور خاک"


def test_an_element_word_of_another_quantity_clears_the_carried_reading() -> None:
    # «پنجره» belongs to U / SHGC, not to the carried R: nothing of the roof reading stays
    s = _turns("حداقل مقاومت حرارتی بام مجاور فضای آزاد در اردبیل", "پنجره چی؟")
    slots = s.engine_slots()
    assert slots.get("quantity") != "r_value"
    assert "family" not in slots
    assert "row" not in slots
    assert slots["city"] == "اردبیل"


def test_an_ai_row_in_a_follow_up_is_validated_when_the_index_agrees() -> None:
    s = _turns(
        "حد مجاز مصرف انرژی کتابخانه در کرمان",
        "برای مهد کودک چطور؟",
        ai=[None, {"rows": [{"label": "مهد کودک", "span": "مهد کودک"}]}],
    )
    assert s.engine_slots()["row"] == "مهد کودک"


def test_an_ai_proposal_that_replaces_a_validated_value_is_asked_never_used() -> None:
    # the AI reads «یو ولیو» as U; today's reader carries R: the system must ask
    s = _turns(
        "حداقل مقاومت حرارتی بام مجاور فضای آزاد در اردبیل",
        "یو ولیوش چی؟",
        ai=[None, {"quantity": {"id": "u_value", "span": "یو ولیوش"}}],
    )
    slots = s.engine_slots()
    assert slots.get("quantity") != "r_value"
    assert s.slots["quantity"].status in ("proposed", "conflict")
    assert "family" not in slots
    assert "row" not in slots


def test_an_unrelated_follow_up_keeps_everything() -> None:
    s = _turns("حداکثر ضریب انتقال حرارتی پنجره ثابت در یزد", "برای کرمان چی؟")
    slots = s.engine_slots()
    assert slots["city"] == "کرمان"
    assert slots["family"] == "window_u"
    assert slots["variant"] == "fixed"
    assert slots["row"] == U_FIXED
