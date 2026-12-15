"""The interpretation layer's conversation state (shadow phase): validated slots persist, AI
proposals never reach the engine unconfirmed, conflicts ask."""

from __future__ import annotations

from mabhas19.interpret.state import ConversationState, apply
from mabhas19.interpret.validate import FIELDS, FieldResult, Reading, Status


def _reading(**fields: tuple[Status, str | None]) -> Reading:
    out = {k: FieldResult(k, "absent") for k in FIELDS}
    for k, (status, value) in fields.items():
        out[k] = FieldResult(
            k, status, value if status != "conflict" else None, "both", ai=value, deterministic="x"
        )
    return Reading(out)


def test_a_validated_city_persists_for_later_questions() -> None:
    s = apply(
        ConversationState(),
        _reading(quantity=("validated", "u_value"), city=("validated", "تهران")),
    )
    s = apply(s, _reading(quantity=("validated", "shgc")))
    assert s.engine_slots()["city"] == "تهران"
    assert s.engine_slots()["quantity"] == "shgc"
    assert s.turn == 2


def test_a_new_validated_value_replaces_the_old_one() -> None:
    s = apply(ConversationState(), _reading(city=("validated", "تهران")))
    s = apply(s, _reading(city=("validated", "تبریز")))
    assert s.engine_slots()["city"] == "تبریز"


def test_a_proposal_never_reaches_the_engine_until_confirmed() -> None:
    s = apply(ConversationState(), _reading(quantity=("proposed", "r_value")))
    assert "quantity" not in s.engine_slots()
    slot = s.get("quantity")
    assert slot is not None
    assert slot.source == "ai_proposed"
    s = s.confirm("quantity", "r_value")
    assert s.engine_slots()["quantity"] == "r_value"
    assert s.get("quantity").source == "user_choice"  # type: ignore[union-attr]


def test_a_proposal_never_replaces_a_validated_value_and_never_keeps_it_in_use() -> None:
    # 2026-12-15 (phase 1): the old value is not silently reused either: the system asks
    s = apply(ConversationState(), _reading(quantity=("validated", "u_value")))
    same = apply(s, _reading(quantity=("proposed", "u_value")))
    assert same.engine_slots()["quantity"] == "u_value"
    s = apply(s, _reading(quantity=("proposed", "r_value")))
    slot = s.get("quantity")
    assert slot is not None
    assert slot.status == "conflict"
    assert slot.alternative == "u_value"
    assert "quantity" not in s.engine_slots()


def test_a_conflict_is_asked_and_never_used() -> None:
    s = apply(ConversationState(), _reading(quantity=("validated", "u_value")))
    s = apply(s, _reading(quantity=("conflict", "r_value")))
    slot = s.get("quantity")
    assert slot is not None
    assert slot.status == "conflict"
    assert "quantity" not in s.engine_slots()
    assert slot.alternative is not None


def test_a_new_quantity_drops_the_old_family_and_variant() -> None:
    s = apply(
        ConversationState(),
        _reading(
            quantity=("validated", "u_value"),
            family=("validated", "window_u"),
            variant=("validated", "fixed"),
            city=("validated", "تهران"),
        ),
    )
    s = apply(s, _reading(quantity=("validated", "r_value")))
    assert s.engine_slots() == {"quantity": "r_value", "city": "تهران"}


def test_a_family_of_the_new_quantity_is_kept() -> None:
    s = apply(ConversationState(), _reading(quantity=("validated", "u_value")))
    s = apply(s, _reading(quantity=("validated", "r_value"), family=("validated", "wall")))
    assert s.engine_slots()["family"] == "wall"


def test_a_variant_needs_its_family() -> None:
    s = apply(
        ConversationState(),
        _reading(quantity=("validated", "r_value"), family=("validated", "wall")),
    )
    s = s.confirm("variant", "fixed")  # not a wall variant
    assert "variant" not in s.engine_slots()
    s = s.confirm("variant", "soil")
    assert s.engine_slots()["variant"] == "soil"


def test_a_certified_climate_never_overrides_a_written_code() -> None:
    s = apply(ConversationState(), _reading(climate=("validated", "4B")))
    assert s.with_certified_climate("3B").engine_slots()["climate"] == "4B"
    s2 = apply(ConversationState(), _reading(city=("validated", "تهران")))
    s2 = s2.with_certified_climate("3B")
    assert s2.get("climate").source == "certified_lookup"  # type: ignore[union-attr]


def test_a_new_city_drops_the_old_citys_certified_climate() -> None:
    s = apply(ConversationState(), _reading(city=("validated", "تهران"))).with_certified_climate(
        "3B"
    )
    s = apply(s, _reading(city=("validated", "کیش")))
    assert "climate" not in s.engine_slots()


def test_rejected_and_absent_fields_change_nothing() -> None:
    s = apply(ConversationState(), _reading(city=("validated", "تهران")))
    s = apply(s, _reading(city=("rejected", None)))
    assert s.engine_slots() == {"city": "تهران"}
