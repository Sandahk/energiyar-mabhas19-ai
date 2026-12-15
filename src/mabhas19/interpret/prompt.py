"""The extractor prompt: the 10 quantity ids, the approved families and their closed variant ids,
the output rules and four examples. No printed row label, table number or value is in it (the
tests check), so the model cannot choose a row or a number. :func:`prompt_hash` pins the exact
prompt + schema in the shadow manifest.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W
from mabhas19.interpret import schema as S

PROMPT_VERSION = "interpret-prompt-1"

_RULES = """\
You read one Persian message from a user of a chatbot about Iran's national building code,
section 19 (energy saving). You ONLY extract what the user wrote. You never answer, never give
a number, never choose a table row, never guess a city or a climate.

Return one JSON object with exactly the fields of the schema:
- intent: value_lookup (asks a regulated number), explanation (asks what / why / how),
  out_of_scope (not about these requirements), unclear.
- quantity: {"id": one id below or null, "span": the user's exact words that name it}.
- city: {"text": the city exactly as written, "span": the same words} or nulls. Only a city the
  user wrote; never a province, never a nearby city.
- climate: {"code": a climate code such as 3B exactly as written, "span": ...} or nulls.
- family: {"id": one family id below or null, "span": the user's word for it}.
- modifiers: words that narrow the thing asked: {"text": exact words, "kind": variant |
  condition | use | rating | area, "variant_id": one variant id of the family, or null}.
- numbers: every number the user wrote, {"text": exactly as written, "unit": as written or ""}.
- unresolved_text: every other word of the message you did not put in a field (do not drop
  words; question words like «چقدر», «حداقل», «در» may be left out).
- refers_to_previous: true when the message only makes sense with the previous question
  («برای اصفهان چی؟»).
Every span and text must be copied character for character from the message. Use null when the
user did not write it. Do not translate, correct or complete the user's words."""


def _quantities() -> str:
    lines = ["Quantity ids (the printed name of each):"]
    lines += [f"- {q.id}: {Q.CANONICAL[q.id]}" for q in Q.QUANTITIES]
    return "\n".join(lines)


def _families() -> str:
    lines = ["Family ids (an everyday word for several kinds of one thing), with variant ids:"]
    for f in W.FAMILIES:
        variants = "; ".join(f"{v.id} = {v.hint}" for v in S.VARIANTS[f.name])
        lines.append(f"- {f.name}: «{f.shown}» (quantity {S.FAMILY_QUANTITY[f.name]}): {variants}")
    return "\n".join(lines)


def _ex(question: str, out: dict[str, Any]) -> str:
    return f"Message: {question}\nJSON: {json.dumps(out, ensure_ascii=False)}"


def _none(key: str) -> dict[str, Any]:
    return {key: None, "span": ""}


EXAMPLES: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟",
        {
            "intent": "value_lookup",
            "quantity": {"id": "u_value", "span": "U-value"},
            "city": {"text": "تهران", "span": "تهران"},
            "climate": _none("code"),
            "family": {"id": "window_u", "span": "پنجره"},
            "modifiers": [{"text": "ثابت", "kind": "variant", "variant_id": "fixed"}],
            "numbers": [],
            "unresolved_text": [],
            "refers_to_previous": False,
        },
    ),
    (
        "حداقل مقاومت حرارتی کف روی خاک در اقلیم 4B",
        {
            "intent": "value_lookup",
            "quantity": {"id": "r_value", "span": "مقاومت حرارتی"},
            "city": _none("text"),
            "climate": {"code": "4B", "span": "4B"},
            "family": {"id": "floor", "span": "کف"},
            "modifiers": [{"text": "روی خاک", "kind": "variant", "variant_id": "soil"}],
            "numbers": [],
            "unresolved_text": [],
            "refers_to_previous": False,
        },
    ),
    (
        "قیمت شیشه دوجداره چنده؟",
        {
            "intent": "out_of_scope",
            "quantity": _none("id"),
            "city": _none("text"),
            "climate": _none("code"),
            "family": _none("id"),
            "modifiers": [],
            "numbers": [],
            "unresolved_text": ["قیمت", "شیشه", "دوجداره"],
            "refers_to_previous": False,
        },
    ),
    (
        "برای اصفهان چی؟",
        {
            "intent": "value_lookup",
            "quantity": _none("id"),
            "city": {"text": "اصفهان", "span": "اصفهان"},
            "climate": _none("code"),
            "family": _none("id"),
            "modifiers": [],
            "numbers": [],
            "unresolved_text": [],
            "refers_to_previous": True,
        },
    ),
)


def system_prompt(*, inline_schema: bool = False) -> str:
    parts = [_RULES, _quantities(), _families()]
    if inline_schema:  # a model without JSON mode gets the schema in the prompt
        parts.append("JSON schema:\n" + json.dumps(S.JSON_SCHEMA, ensure_ascii=False))
    parts.append("Examples:\n" + "\n\n".join(_ex(q, o) for q, o in EXAMPLES))
    return "\n\n".join(parts)


def user_turn(message: str, previous: dict[str, str] | None = None) -> str:
    """The message, with the previous validated slots (ids and printed names only) when the
    conversation has some."""
    if not previous:
        return f"Message: {message}"
    ctx = json.dumps(previous, ensure_ascii=False, sort_keys=True)
    return f"Previous question (validated): {ctx}\nMessage: {message}"


def messages(
    message: str, previous: dict[str, str] | None = None, *, inline_schema: bool = False
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(inline_schema=inline_schema)},
        {"role": "user", "content": user_turn(message, previous)},
    ]


def prompt_hash() -> str:
    """sha256 of the prompt (both forms) + the schema: pinned in the shadow manifest."""
    blob = json.dumps(
        {
            "version": PROMPT_VERSION,
            "schema_version": S.SCHEMA_VERSION,
            "prompt": system_prompt(),
            "prompt_inline": system_prompt(inline_schema=True),
            "schema": S.JSON_SCHEMA,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
