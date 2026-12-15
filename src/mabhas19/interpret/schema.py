"""What the AI extractor may return: a closed vocabulary and a strict JSON shape.

There is no field for a value, a printed row label or a table number. Ids are closed enums (the
10 table quantities, the approved families and their variants); free text appears only as spans
the validator must find in the user's message. :func:`parse` turns raw model output into an
:class:`Extraction` or a reason; a malformed field rejects the whole extraction (never repaired).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W

SCHEMA_VERSION = "interpret-extraction-2"  # + rows (context package refs)
INTENTS = ("value_lookup", "explanation", "out_of_scope", "unclear")
QUANTITY_IDS: tuple[str, ...] = tuple(q.id for q in Q.QUANTITIES)
MODIFIER_KINDS = ("variant", "condition", "use", "rating", "area")
# the quantity each approved family belongs to (a strict family names it; the others by cue)
FAMILY_QUANTITY: dict[str, str] = {
    "roof": "r_value",
    "roof_saqf": "r_value",
    "window_u": "u_value",
    "window_shgc": "shgc",
    "wall": "r_value",
    "floor": "r_value",
}
FAMILY_IDS: tuple[str, ...] = tuple(f.name for f in W.FAMILIES)


@dataclass(frozen=True)
class Variant:
    """One printed row of a family, named by a closed id. ``words``: printed words of that row
    that ground it literally in a message (rule 6). No authored gloss: the context arm shows the
    printed row itself."""

    id: str
    row: str
    words: tuple[str, ...]


_FIXED = Variant("fixed", W._U_ROWS[0], ("ثابت",))
_OPERABLE = Variant("operable", W._U_ROWS[1], ("متحرک",))
_ROOF = (
    Variant("open_air", W._ROOF_ROWS[0], ("فضای آزاد",)),
    Variant("semi_open", W._ROOF_ROWS[1], ("نیمه باز",)),
)
VARIANTS: dict[str, tuple[Variant, ...]] = {
    "window_u": (_FIXED, _OPERABLE),
    # SHGC bands: ids carry no digits (rule 7 rejects any number not written by the user), and
    # no word grounds a band (it depends on the written ratio): always a suggestion
    "window_shgc": (
        Variant("lowest", W._SHGC_ROWS[0], ()),
        Variant("low", W._SHGC_ROWS[1], ()),
        Variant("high", W._SHGC_ROWS[2], ()),
        Variant("highest", W._SHGC_ROWS[3], ()),
    ),
    "roof": _ROOF,
    "roof_saqf": _ROOF,
    "wall": (
        Variant("open_air", W._WALL_ROWS[0], ("فضای باز",)),
        Variant("semi_open", W._WALL_ROWS[1], ("نیمه باز",)),
        Variant("soil", W._WALL_ROWS[2], ("خاک",)),
    ),
    "floor": (
        Variant("open_air", W._FLOOR_ROWS[0], ("هوای آزاد",)),
        Variant("semi_open", W._FLOOR_ROWS[1], ("نیمه باز",)),
        Variant("soil", W._FLOOR_ROWS[2], ("خاک",)),
    ),
}
VARIANT_IDS: tuple[str, ...] = tuple(sorted({v.id for vs in VARIANTS.values() for v in vs}))


def variant(family_id: str, variant_id: str) -> Variant | None:
    return next((v for v in VARIANTS.get(family_id, ()) if v.id == variant_id), None)


@dataclass(frozen=True)
class Span:
    """A field with the exact words of the user's message it came from."""

    value: str
    span: str


@dataclass(frozen=True)
class Modifier:
    text: str
    kind: str
    variant_id: str | None = None


@dataclass(frozen=True)
class Number:
    text: str
    unit: str = ""


@dataclass(frozen=True)
class Extraction:
    """One reader's reading of one message (the AI's, or today's deterministic reader's)."""

    intent: str = "unclear"
    quantity: Span | None = None
    city: Span | None = None
    climate: Span | None = None
    family: Span | None = None
    modifiers: tuple[Modifier, ...] = ()
    numbers: tuple[Number, ...] = ()
    unresolved_text: tuple[str, ...] = ()
    refers_to_previous: bool = False
    rows: tuple[Span, ...] = ()  # value: a row ref of the context package
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict[str, Any]:
        def sp(s: Span | None, key: str) -> dict[str, Any]:
            return {key: s.value if s else None, "span": s.span if s else ""}

        return {
            "intent": self.intent,
            "quantity": sp(self.quantity, "id"),
            "city": sp(self.city, "text"),
            "climate": sp(self.climate, "code"),
            "family": sp(self.family, "id"),
            "modifiers": [
                {"text": m.text, "kind": m.kind, "variant_id": m.variant_id} for m in self.modifiers
            ],
            "numbers": [{"text": n.text, "unit": n.unit} for n in self.numbers],
            "unresolved_text": list(self.unresolved_text),
            "refers_to_previous": self.refers_to_previous,
            "rows": [{"ref": r.value, "span": r.span} for r in self.rows],
        }


def _nullable(enum: tuple[str, ...] | None = None) -> dict[str, Any]:
    if enum is None:
        return {"type": ["string", "null"]}
    return {"type": ["string", "null"], "enum": [*enum, None]}


def _slot(key: str, enum: tuple[str, ...] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {key: _nullable(enum), "span": {"type": "string"}},
        "required": [key, "span"],
        "additionalProperties": False,
    }


JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "quantity": _slot("id", QUANTITY_IDS),
        "city": _slot("text"),
        "climate": _slot("code"),
        "family": _slot("id", FAMILY_IDS),
        "modifiers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "kind": {"type": "string", "enum": list(MODIFIER_KINDS)},
                    "variant_id": _nullable(VARIANT_IDS),
                },
                "required": ["text", "kind", "variant_id"],
                "additionalProperties": False,
            },
        },
        "numbers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["text", "unit"],
                "additionalProperties": False,
            },
        },
        "unresolved_text": {"type": "array", "items": {"type": "string"}},
        "refers_to_previous": {"type": "boolean"},
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"ref": {"type": "string"}, "span": {"type": "string"}},
                "required": ["ref", "span"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "intent",
        "quantity",
        "city",
        "climate",
        "family",
        "modifiers",
        "numbers",
        "unresolved_text",
        "refers_to_previous",
        "rows",
    ],
    "additionalProperties": False,
}


class ParseError(ValueError):
    """The output is not a well-formed extraction (the whole extraction is rejected)."""


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def _str(x: Any, where: str) -> str:
    if not isinstance(x, str):
        raise ParseError(f"{where}: not a string")
    return x


def _slot_of(d: dict[str, Any], name: str, key: str, enum: tuple[str, ...] | None) -> Span | None:
    s = d.get(name)
    if s is None:
        return None
    if not isinstance(s, dict) or set(s) != {key, "span"}:
        raise ParseError(f"{name}: expected exactly {{{key}, span}}")
    value = s[key]
    if value is None or value == "":
        return None
    value = _str(value, f"{name}.{key}")
    if enum is not None and value not in enum:
        raise ParseError(f"{name}.{key}: {value!r} is not in the closed vocabulary")
    return Span(value, _str(s["span"], f"{name}.span"))


def parse(raw: str | dict[str, Any]) -> Extraction:  # noqa: PLR0912
    """The model output as an :class:`Extraction`; :class:`ParseError` for anything else
    (unknown keys, ids outside the closed vocabulary, wrong types)."""
    if isinstance(raw, str):
        try:
            d = json.loads(_FENCE.sub("", raw))
        except json.JSONDecodeError as exc:
            raise ParseError(f"not JSON: {exc.msg}") from exc
    else:
        d = raw
    if not isinstance(d, dict):
        raise ParseError("not a JSON object")
    extra = set(d) - set(JSON_SCHEMA["properties"])
    if extra:
        raise ParseError(f"unknown fields {sorted(extra)}")
    intent = d.get("intent", "unclear")
    if intent not in INTENTS:
        raise ParseError(f"intent {intent!r}")
    modifiers = []
    for m in d.get("modifiers") or []:
        if not isinstance(m, dict) or not set(m) <= {"text", "kind", "variant_id"}:
            raise ParseError("modifier: wrong shape")
        kind = _str(m.get("kind"), "modifier.kind")
        if kind not in MODIFIER_KINDS:
            raise ParseError(f"modifier.kind {kind!r}")
        vid = m.get("variant_id")
        if vid is not None and vid not in VARIANT_IDS:
            raise ParseError(f"modifier.variant_id {vid!r}")
        modifiers.append(Modifier(_str(m.get("text"), "modifier.text"), kind, vid))
    numbers = []
    for n in d.get("numbers") or []:
        if not isinstance(n, dict) or not set(n) <= {"text", "unit"}:
            raise ParseError("number: wrong shape")
        numbers.append(Number(_str(n.get("text"), "number.text"), str(n.get("unit") or "")))
    unresolved = d.get("unresolved_text") or []
    if not isinstance(unresolved, list):
        raise ParseError("unresolved_text: not a list")
    rows = []
    for r in d.get("rows") or []:
        if not isinstance(r, dict) or set(r) != {"ref", "span"}:
            raise ParseError("row: expected exactly {ref, span}")
        rows.append(Span(_str(r["ref"], "row.ref"), _str(r["span"], "row.span")))
    refers = d.get("refers_to_previous", False)
    if not isinstance(refers, bool):
        raise ParseError("refers_to_previous: not a boolean")
    return Extraction(
        intent=intent,
        quantity=_slot_of(d, "quantity", "id", QUANTITY_IDS),
        city=_slot_of(d, "city", "text", None),
        climate=_slot_of(d, "climate", "code", None),
        family=_slot_of(d, "family", "id", FAMILY_IDS),
        modifiers=tuple(modifiers),
        numbers=tuple(numbers),
        unresolved_text=tuple(_str(u, "unresolved_text") for u in unresolved),
        refers_to_previous=refers,
        rows=tuple(rows),
        raw=d,
    )
