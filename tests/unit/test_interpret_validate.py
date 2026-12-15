"""The interpretation layer's validator (shadow phase): no field escapes the user's words or the
certified catalogues, whatever the AI returns."""

from __future__ import annotations

import json
import random
import re
from functools import cache
from typing import Any

import pytest
from tests.unit.test_natural1 import _engine

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W
from mabhas19.interpret import context as C
from mabhas19.interpret import deterministic as D
from mabhas19.interpret import prompt as P
from mabhas19.interpret import schema as S
from mabhas19.interpret.validate import Catalogue, grounded, norm, validate

TEHRAN_WINDOW = "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟"
U_FIXED = "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – ثابت"


@cache
def _cat() -> Catalogue:
    return Catalogue.from_store(_engine().store)


def _out(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "intent": "value_lookup",
        "quantity": {"id": None, "span": ""},
        "city": {"text": None, "span": ""},
        "climate": {"code": None, "span": ""},
        "family": {"id": None, "span": ""},
        "modifiers": [],
        "numbers": [],
        "unresolved_text": [],
        "refers_to_previous": False,
    }
    base.update(over)
    return base


def _run(message: str, out: dict[str, Any]) -> Any:
    return validate(message, S.parse(out), D.read(message, _cat()), _cat())


def _tehran(**over: Any) -> dict[str, Any]:
    good = {
        "quantity": {"id": "u_value", "span": "U-value"},
        "city": {"text": "تهران", "span": "تهران"},
        "family": {"id": "window_u", "span": "پنجره"},
        "modifiers": [{"text": "ثابت", "kind": "variant", "variant_id": "fixed"}],
    }
    good.update(over)
    return _out(**good)


# ---------------------------------------------------------------- schema and prompt


def test_the_schema_has_no_value_table_or_answer_field() -> None:
    blob = json.dumps(S.JSON_SCHEMA)
    for word in ('value"', "table", "record", "answer", "label"):
        assert word not in blob.replace("u_value", "").replace("r_value", "")
    # rows are refs into this question's context package, never a printed label
    assert S.JSON_SCHEMA["properties"]["rows"]["items"]["required"] == ["ref", "span"]


def test_the_variants_are_exactly_the_family_rows() -> None:
    for fam in W.FAMILIES:
        assert {v.row for v in S.VARIANTS[fam.name]} == set(fam.rows), fam.name
        assert all(not re.search(r"\d", v.id) for v in S.VARIANTS[fam.name])
    assert set(S.FAMILY_QUANTITY) == set(S.FAMILY_IDS)
    for fam in W.FAMILIES:
        q = Q.BY_ID[S.FAMILY_QUANTITY[fam.name]]
        assert fam.cue.search(Q.CANONICAL[q.id]) or (fam.quantity == q.id), fam.name


def test_the_prompt_names_no_printed_row_and_no_table_number() -> None:
    store = _engine().store
    text = P.system_prompt() + P.system_prompt(inline_schema=True)
    rows = {r for q in Q.QUANTITIES for r in q.rows(store)}
    assert len(rows) > 50
    assert [r for r in rows if r in text] == []
    assert not re.search(r"19\s*-\s*\d", text)
    assert P.prompt_hash() == P.prompt_hash()


def test_the_prompt_examples_pass_the_validator() -> None:
    for message, out in P.EXAMPLES:
        r = _run(message, out)
        assert r.rejected == "", (message, r.rejected)
        assert r.field_rejections == (), (message, r.field_rejections)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        json.dumps(_out(value="1.5")),  # no field for a value
        json.dumps(_out(quantity={"id": "u_value_max", "span": "U"})),
        json.dumps(_out(family={"id": "door", "span": "در"})),
        json.dumps(_out(intent="answer")),
        json.dumps(_out(modifiers=[{"text": "x", "kind": "row", "variant_id": None}])),
        json.dumps(_out(modifiers=[{"text": "x", "kind": "variant", "variant_id": "glass"}])),
        json.dumps(_out(refers_to_previous="yes")),
    ],
)
def test_malformed_output_is_rejected_whole(bad: str) -> None:
    with pytest.raises(S.ParseError):
        S.parse(bad)


def test_a_fenced_json_block_parses() -> None:
    assert S.parse("```json\n" + json.dumps(_tehran()) + "\n```").quantity is not None


# ---------------------------------------------------------------- the rules


def test_a_correct_extraction_is_validated_by_both_readers() -> None:
    r = _run(TEHRAN_WINDOW, _tehran())
    assert r.used() == {
        "quantity": "u_value",
        "city": "تهران",
        "family": "window_u",
        "variant": "fixed",
        "row": U_FIXED,  # today's row reading (the AI returned no row ref)
    }
    assert {k for k, f in r.fields.items() if f.used and f.origin != "both"} == {"row"}


@pytest.mark.parametrize(
    ("city", "why"),
    [
        ("لواسان", "not a whole certified"),  # not in the catalogue
        ("بندر", "not a whole certified"),  # a word of a city
        ("اصفهان", "not written"),  # certified but not written
        ("تهرون", "not a whole certified"),  # a spelling the catalogue does not print
    ],
)
def test_a_city_must_be_a_written_whole_catalogue_name(city: str, why: str) -> None:
    message = f"حداکثر U-Value پنجره ثابت در {city if city != 'اصفهان' else 'تهران'}"
    out = _out(
        quantity={"id": "u_value", "span": "U-Value"},
        city={"text": city, "span": city},
        family={"id": "window_u", "span": "پنجره"},
        modifiers=[{"text": "ثابت", "kind": "variant", "variant_id": "fixed"}],
        unresolved_text=[city] if city != "اصفهان" else [],
    )
    r = _run(message, out)
    if city == "اصفهان":
        assert r.rejected or r.fields["city"].status in ("rejected", "validated")
        assert r.used().get("city") != "اصفهان"
        return
    assert r.used().get("city") is None
    assert any(why in x for x in r.field_rejections), r.field_rejections


def test_a_multi_word_city_is_validated_by_its_catalogue_name() -> None:
    message = "حداقل مقاومت حرارتی سقف مجاور فضای آزاد در پارس‌آباد مغان"
    out = _out(
        quantity={"id": "r_value", "span": "مقاومت حرارتی"},
        city={"text": "پارس‌آباد مغان", "span": "پارس‌آباد مغان"},
        family={"id": "roof_saqf", "span": "سقف"},
        modifiers=[{"text": "مجاور فضای آزاد", "kind": "variant", "variant_id": "open_air"}],
    )
    assert _run(message, out).used()["city"] == "پارس آباد مغان"


def test_a_number_the_user_did_not_write_rejects_the_whole_extraction() -> None:
    out = _tehran(numbers=[{"text": "1.97", "unit": "W/m2K"}])
    r = _run(TEHRAN_WINDOW, out)
    assert "numbers not in the message" in r.rejected
    # rule 9: exactly today's deterministic reading
    det = validate(TEHRAN_WINDOW, None, D.read(TEHRAN_WINDOW, _cat()), _cat())
    assert r.used() == det.used()


def test_a_number_hidden_in_any_text_rejects_the_whole_extraction() -> None:
    out = _tehran(unresolved_text=["حداکثر ۱/۹۷"])
    assert "numbers not in the message" in _run(TEHRAN_WINDOW, out).rejected


def test_dropped_words_reject_the_whole_extraction() -> None:
    message = "حداکثر U-Value پنجره ثابت آلومینیومی در تهران"
    out = _out(
        quantity={"id": "u_value", "span": "U-Value"},
        city={"text": "تهران", "span": "تهران"},
        family={"id": "window_u", "span": "پنجره"},
        modifiers=[{"text": "ثابت", "kind": "variant", "variant_id": "fixed"}],
    )
    r = _run(message, out)
    assert "words dropped" in r.rejected
    assert "الومینیومی" in r.rejected or "آلومینیومی" in r.rejected


def test_a_quantity_swap_is_a_conflict_and_never_used() -> None:
    message = "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز"
    out = _out(
        quantity={"id": "u_value", "span": "مقاومت حرارتی"},
        city={"text": "تبریز", "span": "تبریز"},
        unresolved_text=["دیوار", "خارجی", "مجاور", "خاک"],
    )
    r = _run(message, out)
    assert r.fields["quantity"].status == "conflict"
    assert "quantity" not in r.used()


def test_a_quantity_only_the_ai_found_is_a_proposal() -> None:
    message = "عایق دیوار تو تبریز چقدر باید باشه"
    out = _out(
        quantity={"id": "r_value", "span": "عایق"},
        city={"text": "تبریز", "span": "تبریز"},
        family={"id": "wall", "span": "دیوار"},
    )
    r = _run(message, out)
    assert r.fields["quantity"].status == "proposed"
    assert r.fields["family"].status == "proposed"
    assert r.used() == {"city": "تبریز"}


def test_an_ungrounded_span_is_rejected() -> None:
    out = _tehran(quantity={"id": "u_value", "span": "ضریب انتقال حرارت"})
    r = _run(TEHRAN_WINDOW, out)
    assert r.fields["quantity"].origin == "deterministic"  # the AI's field was rejected
    assert any("span not in the message" in x for x in r.field_rejections)


@pytest.mark.parametrize(
    ("message", "code", "why"),
    [
        # «3» is not written at all: rule 7 rejects the whole extraction first
        ("حداکثر U-Value پنجره ثابت در تهران", "3B", "numbers not in the message"),
        ("حداکثر شدت مصرف انرژی مجاز بیمارستان در اقلیم 5C", "5C", "not printed"),
    ],
)
def test_a_climate_code_must_be_written_and_printed(message: str, code: str, why: str) -> None:
    qid = "u_value" if "U-Value" in message else "eui"
    out = _out(
        quantity={"id": qid, "span": "U-Value" if qid == "u_value" else "شدت مصرف"},
        climate={"code": code, "span": code},
        unresolved_text=norm(message).split(),
    )
    r = _run(message, out)
    assert r.used().get("climate") is None
    assert why in r.rejected or any(why in x for x in r.field_rejections), r


def test_a_family_of_another_quantity_is_rejected() -> None:
    out = _tehran(family={"id": "wall", "span": "پنجره"})
    r = _run(TEHRAN_WINDOW, out)
    assert r.used().get("family") == "window_u"  # today's reading stands
    assert r.fields["family"].status == "conflict" or r.field_rejections


def test_a_variant_without_a_printed_word_is_only_a_suggestion() -> None:
    message = "حداکثر U-Value پنجره‌ای که باز نمیشه در تهران"
    out = _out(
        quantity={"id": "u_value", "span": "U-Value"},
        city={"text": "تهران", "span": "تهران"},
        family={"id": "window_u", "span": "پنجره"},
        modifiers=[{"text": "که باز نمیشه", "kind": "variant", "variant_id": "fixed"}],
    )
    r = _run(message, out)
    assert r.fields["variant"].status == "proposed"
    assert "variant" not in r.used()


def test_no_ai_output_is_todays_reading() -> None:
    det = D.read(TEHRAN_WINDOW, _cat())
    r = validate(TEHRAN_WINDOW, None, det, _cat())
    assert r.rejected == "no AI extraction"
    assert all(f.origin in ("deterministic", "none") for f in r.fields.values())


# ---------------------------------------------------------------- property: no escape


_MESSAGES = (
    TEHRAN_WINDOW,
    "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در پارس آباد مغان",
    "حداکثر SHGC پنجره در کیش با نسبت ۳۰ درصد",
    "عایق کف تو بندر بوشهر چقدر باید باشه",
    "ضریب هدایت حرارتی چوب تبریزی چقدره؟",
    "حداکثر U-Value در ورودی در اقلیم 3B",
    "قیمت شیشه دوجداره در لواسان چنده؟",
)
_FOREIGN = ("اصفهان", "شیراز", "1.97", "۰/۴۸", "5C", "4B", "سقف", "لواسان", "بندر", "U")


def _random_out(rng: random.Random, message: str) -> dict[str, Any]:
    ws = norm(message).split()

    def text() -> str:
        if rng.random() < 0.3:
            return rng.choice(_FOREIGN)
        i = rng.randrange(len(ws))
        return " ".join(ws[i : i + rng.randint(1, 3)])

    def maybe(xs: tuple[str, ...]) -> str | None:
        return rng.choice(xs) if rng.random() < 0.7 else None

    return _out(
        intent=rng.choice(S.INTENTS),
        quantity={"id": maybe(S.QUANTITY_IDS), "span": text()},
        city={"text": text() if rng.random() < 0.7 else None, "span": text()},
        climate={"code": maybe(("3B", "4B", "5C", "0B", "9Z")), "span": text()},
        family={"id": maybe(S.FAMILY_IDS), "span": text()},
        modifiers=[
            {"text": text(), "kind": "variant", "variant_id": maybe(S.VARIANT_IDS)}
            for _ in range(rng.randint(0, 2))
        ],
        numbers=[{"text": text(), "unit": ""} for _ in range(rng.randint(0, 1))],
        unresolved_text=ws if rng.random() < 0.6 else [],
    )


def test_no_random_extraction_escapes_the_message_or_the_catalogues() -> None:
    rng = random.Random(20261215)
    cat = _cat()
    used_any = 0
    for _ in range(3000):
        message = rng.choice(_MESSAGES)
        r = _run(message, _random_out(rng, message))
        used = r.used()
        used_any += bool(used)
        written_codes = {f"{a}{b.upper()}" for a, b in Q._CODE.findall(norm(message))}
        if "city" in used:
            assert used["city"] in cat.city_names.values()
            assert grounded(used["city"], message) or any(
                grounded(p, message) for p in (used["city"].replace(" آباد", "‌آباد"),)
            )
        if "climate" in used:
            assert used["climate"] in written_codes
            assert used["climate"] in cat.codes_for(used.get("quantity"))
        if "quantity" in used:
            assert used["quantity"] in S.QUANTITY_IDS
        if "family" in used:
            assert S.FAMILY_QUANTITY[used["family"]] == used.get("quantity")
        if "variant" in used:
            assert S.variant(used.get("family", ""), used["variant"]) is not None
        # a field the AI alone found is never used unless it is literal (city / climate /
        # a printed variant word)
        for name in ("quantity", "family"):
            f = r.fields[name]
            assert not (f.used and f.origin == "ai"), (message, name)
        for n in r.numbers:
            assert grounded(n, message)
    assert used_any > 100


# ---------------------------------------------------------------- the row rule (context arms)


def _ctx(message: str) -> Any:
    return C.build(message, {}, _cat(), "structured")


def _ref(pkg: Any, label: str) -> str:
    return next(ref for ref, (_, lab) in pkg.rows.items() if lab == label)


def _run_ctx(message: str, out: dict[str, Any]) -> Any:
    pkg = _ctx(message)
    return validate(message, S.parse(out), D.read(message, _cat()), _cat(), pkg), pkg


def _wall(message: str, rows: list[dict[str, str]], **over: Any) -> dict[str, Any]:
    base = {
        "quantity": {"id": "r_value", "span": "مقاومت حرارتی"},
        "city": {"text": "تبریز", "span": "تبریز"},
        "family": {"id": "wall", "span": "دیوار"},
        "rows": rows,
        "unresolved_text": norm(message).split(),
    }
    base.update(over)
    return _out(**base)


SOIL = "دیوار خارجی مجاور خاک"


def test_a_row_the_identity_index_agrees_with_is_validated() -> None:
    message = "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز"
    pkg = _ctx(message)
    r, _ = _run_ctx(
        message, _wall(message, [{"ref": _ref(pkg, SOIL), "span": "دیوار خارجی مجاور خاک"}])
    )
    assert r.fields["row"].status == "validated"
    assert r.fields["row"].origin == "both"
    assert r.used()["row"] == SOIL


def test_a_row_only_the_ai_reads_is_a_suggestion() -> None:
    message = "حداقل مقاومت حرارتی دیوار زیرزمین در تبریز"  # «زیرزمین»: not a printed word
    pkg = _ctx(message)
    r, _ = _run_ctx(message, _wall(message, [{"ref": _ref(pkg, SOIL), "span": "دیوار زیرزمین"}]))
    assert r.fields["row"].status == "proposed"
    assert "row" not in r.used()


def test_a_row_ref_outside_the_package_or_the_quantity_is_rejected() -> None:
    message = "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز"
    pkg = _ctx(message)
    r, _ = _run_ctx(message, _wall(message, [{"ref": "T9.r99", "span": "دیوار"}]))
    assert any("not a row of this question's context" in x for x in r.field_rejections)
    wood = next(
        ref for ref, (d, _) in pkg.rows.items() if d.endswith("material_thermal_properties")
    )
    r, _ = _run_ctx(message, _wall(message, [{"ref": wood, "span": "تبریز"}]))
    assert any("not a row of the reading's quantity" in x for x in r.field_rejections)
    assert r.used().get("row") == SOIL  # today's row reading stands


def test_several_rows_are_never_chosen() -> None:
    message = "حداقل مقاومت حرارتی دیوار در تبریز"
    pkg = _ctx(message)
    refs = [
        {"ref": ref, "span": "دیوار"}
        for ref, (_, lab) in pkg.rows.items()
        if lab.startswith("دیوار")
    ]
    assert len(refs) == 3
    r, _ = _run_ctx(message, _wall(message, refs))
    assert "row" not in r.used()
    assert any("more than one" in x for x in r.field_rejections)


def test_row_refs_are_ids_not_numbers_the_ai_wrote() -> None:
    message = "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز"
    pkg = _ctx(message)
    r, _ = _run_ctx(message, _wall(message, [{"ref": _ref(pkg, SOIL), "span": "مجاور خاک"}]))
    assert r.rejected == ""
