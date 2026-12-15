"""The deterministic validator: every AI field is checked against the user's own words and the
certified catalogues, then compared with today's deterministic reader (design section 4).

Rules
1. grounding - every span / text appears literally in the message (after letter, digit and
   space normalization); otherwise that field is rejected;
2. quantity - one of the 10 ids; the same id as the deterministic reader: validated; another id:
   conflict (the system asks); only the AI: proposed (the user confirms);
3. city - the text is one whole certified catalogue key written in the message (no fuzzy or
   nearest city); otherwise rejected;
4. climate - a climate code written in the message and printed in the quantity's climate table;
5. family - an approved family whose word is in its span and whose quantity is the reading's;
6. variant - a closed variant of that family: validated only if a printed word of its row is in
   the message, otherwise a suggestion (proposed);
7. numbers - every number the AI wrote anywhere appears in the message; any other number rejects
   the whole extraction;
8. nothing dropped - every content word is covered by some field, ``unresolved_text`` or the
   filler list; otherwise the whole extraction is rejected;
9. fallback - a rejected extraction leaves exactly the deterministic reading.

Nothing here reads a value or a row of a table, and nothing here calls a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W
from mabhas19.api.cities import city_key
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Catalogue

if TYPE_CHECKING:
    from mabhas19.interpret.context import Package

Status = Literal["validated", "proposed", "conflict", "rejected", "absent"]
Origin = Literal["both", "ai", "deterministic", "none"]
FIELDS = ("quantity", "city", "climate", "family", "variant", "row")
# value-request, question and politeness words that need no field (rule 8)
FILLERS = (
    Q.FILLERS
    | Q.CHE_WORDS
    | frozenset(
        {
            "چه",
            "چی",
            "چیه",
            "ای",
            "یه",
            "یک",
            "ها",
            "های",
            "ی",
            "آیا",
            "سلام",
            "لطفا",
            "لطفاً",
            "ممنون",
            "میشه",
            "بگید",
            "بگو",
            "بدونم",
            "میخوام",
            "میخواستم",
            "داشته",
            "باشه",
            "بشه",
            "هستش",
            "عددش",
            "مقدارش",
        }
    )
)
_WORD = re.compile(r"[^\W\d_]+|\d+(?:[./٫]\d+)?")
_DIGIT_RUN = re.compile(r"\d+")
_PUNCT = re.compile(r"[؟?!،,;:«»\"'()\[\]]")


def norm(text: str) -> str:
    """Persian letter forms, Latin digits, ZWNJ as a space, lower-case Latin, punctuation
    removed, single spaces: the form spans are compared in."""
    t = W.letters(text).translate(Q._DIGITS).replace("‌", " ").lower()
    return " ".join(_PUNCT.sub(" ", t).split())


def words(text: str) -> list[str]:
    return _WORD.findall(norm(text))


def grounded(span: str, message: str) -> bool:
    """``span`` is a run of whole words of ``message`` (rule 1)."""
    s = norm(span)
    return bool(s) and f" {s} " in f" {norm(message)} "


@dataclass(frozen=True)
class FieldResult:
    """One field after validation: the value used (if validated), and why."""

    name: str
    status: Status
    value: str | None = None
    origin: Origin = "none"
    span: str = ""
    ai: str | None = None  # the AI's value (also when rejected)
    deterministic: str | None = None
    reason: str = ""

    @property
    def used(self) -> str | None:
        """The value the system may send to the engine (validated only)."""
        return self.value if self.status == "validated" else None


@dataclass(frozen=True)
class Reading:
    """The validated reading of one message."""

    fields: dict[str, FieldResult]
    rejected: str = ""  # why the whole AI extraction was rejected ("" if it was not)
    intent: str = "unclear"
    refers_to_previous: bool = False
    numbers: tuple[str, ...] = ()
    unresolved_text: tuple[str, ...] = ()
    field_rejections: tuple[str, ...] = field(default=())
    # carried slots this message replaces with something not read (fail closed: never reused)
    cleared: tuple[str, ...] = ()

    def used(self) -> dict[str, str]:
        return {k: v for k, f in self.fields.items() if (v := f.used) is not None}


# ---------------------------------------------------------------- whole-extraction checks


def _strings(x: Any) -> Iterator[str]:
    """Every string of the output, except context-package row refs («T1.r3»: ids, not numbers
    the AI wrote)."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if k != "ref":
                yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def foreign_numbers(ex: S.Extraction, message: str) -> list[str]:
    """Rule 7: digit runs anywhere in the AI output that the message does not contain."""
    written = set(_DIGIT_RUN.findall(norm(message)))
    source = ex.raw or ex.to_dict()
    out = []
    for s in _strings(source):
        out += [d for d in _DIGIT_RUN.findall(norm(s)) if d not in written]
    return sorted(set(out))


def _covering_text(ex: S.Extraction) -> Iterable[str]:
    for sp in (ex.quantity, ex.city, ex.climate, ex.family):
        if sp is not None:
            yield sp.span
            yield sp.value
    for m in ex.modifiers:
        yield m.text
    for n in ex.numbers:
        yield n.text
    for r in ex.rows:
        yield r.span
    yield from ex.unresolved_text


def dropped_words(ex: S.Extraction, message: str) -> list[str]:
    """Rule 8: content words of the message no field accounts for."""
    covered = {w for t in _covering_text(ex) for w in words(t)}
    out = []
    for w in words(message):
        if w in FILLERS or w in covered:
            continue
        if Q._CODE.fullmatch(w):
            continue
        out.append(w)
    return out


# ---------------------------------------------------------------- per-field checks


def _check_quantity(sp: S.Span | None, message: str) -> tuple[str | None, str]:
    if sp is None:
        return None, ""
    if sp.value not in S.QUANTITY_IDS:
        return None, "quantity: not one of the 10 ids"
    if not grounded(sp.span, message):
        return None, "quantity: span not in the message"
    return sp.value, ""


def _check_city(sp: S.Span | None, message: str, cat: Catalogue) -> tuple[str | None, str]:
    if sp is None:
        return None, ""
    name = cat.city_names.get(city_key(sp.value))
    if name is None:
        return None, "city: not a whole certified catalogue name"
    if not grounded(sp.value, message) or (sp.span and not grounded(sp.span, message)):
        return None, "city: not written in the message"
    return name, ""


def _code(text: str) -> str | None:
    m = Q._CODE.fullmatch(norm(text).replace(" ", ""))
    return f"{m.group(1)}{m.group(2).upper()}" if m else None


def _check_climate(
    sp: S.Span | None, message: str, cat: Catalogue, quantity: str | None
) -> tuple[str | None, str]:
    if sp is None:
        return None, ""
    code = _code(sp.value)
    if code is None:
        return None, "climate: not a climate code"
    written = {f"{a}{b.upper()}" for a, b in Q._CODE.findall(norm(message))}
    if code not in written or not grounded(sp.span or sp.value, message):
        return None, "climate: the code is not written in the message"
    if code not in cat.codes_for(quantity):
        return None, "climate: the code is not printed in the quantity's table"
    return code, ""


def _family_of(name: str) -> W.Family | None:
    return next((f for f in W.FAMILIES if f.name == name), None)


def _check_family(sp: S.Span | None, message: str, quantity: str | None) -> tuple[str | None, str]:
    if sp is None:
        return None, ""
    fam = _family_of(sp.value)
    if fam is None:
        return None, "family: not an approved family"
    if not grounded(sp.span, message) or not fam.word.search(W.letters(sp.span)):
        return None, "family: its word is not in the message"
    if quantity is None or S.FAMILY_QUANTITY[fam.name] != quantity:
        return None, "family: not a family of the reading's quantity"
    return fam.name, ""


def _check_variants(
    mods: Iterable[S.Modifier], message: str, family: str | None
) -> tuple[str | None, bool, str]:
    """(variant id, literally grounded, reason) of the variant modifiers."""
    found: dict[str, bool] = {}
    for m in mods:
        if m.kind != "variant" or m.variant_id is None:
            continue
        if not grounded(m.text, message):
            return None, False, "variant: text not in the message"
        v = S.variant(family or "", m.variant_id)
        if v is None:
            return None, False, "variant: not a variant of the reading's family"
        literal = any(f" {norm(w)} " in f" {norm(message)} " for w in v.words)
        found[v.id] = found.get(v.id, False) or literal
    if len(found) > 1:
        return None, False, "variant: more than one"
    if not found:
        return None, False, ""
    vid, literal = next(iter(found.items()))
    return vid, literal, ""


# ---------------------------------------------------------------- merge with today's reader


def _merge(  # noqa: PLR0913
    name: str,
    ai: str | None,
    det: str | None,
    *,
    literal: bool,
    span: str = "",
    reason: str = "",
    ai_raw: str | None = None,
) -> FieldResult:
    """``literal``: the AI value was checked against the catalogue and the message (city,
    climate, a variant with a printed word), so it is used even without the other reader."""
    seen = ai_raw if ai is None else ai

    def out(status: Status, value: str | None, origin: Origin, why: str = "") -> FieldResult:
        return FieldResult(name, status, value, origin, span, seen, det, why)

    if ai is None and det is None:
        return out("rejected" if reason else "absent", None, "none", reason)
    if ai is None:
        return out("validated", det, "deterministic", reason)
    if det is None:
        return out("validated" if literal else "proposed", ai, "ai")
    if ai == det:
        return out("validated", ai, "both")
    return out("conflict", None, "both", f"{name}: readers disagree")


def _det_climate(det: S.Extraction, cat: Catalogue, quantity: str | None) -> str | None:
    """Today's written code, kept only if the quantity's table prints it."""
    code = det.climate.value if det.climate else None
    return code if code is not None and code in cat.codes_for(quantity) else None


def det_row(
    message: str, det: S.Extraction, cat: Catalogue, carried: str | None = None
) -> str | None:
    """Today's row reading: the one printed row of the quantity's tables (the carried quantity
    in a follow-up that names none) the identity index says the message names exactly."""
    return cat.exact_row(message, det.quantity.value if det.quantity else carried)


def displaced(
    message: str, det: S.Extraction, cat: Catalogue, prev: Mapping[str, str]
) -> tuple[str, ...]:
    """The carried slots a follow-up replaces with something no reader resolved, so they are
    never reused: an element word of another quantity's family (the whole reading goes), or a
    printed row of the carried quantity other than the carried row."""
    q_old = prev.get("quantity")
    if q_old is None or (det.quantity is not None and det.quantity.value != q_old):
        return ()  # nothing carried, or a new quantity (its own rule drops the old reading)
    text = W.letters(message)
    words_of = [f for f in W.FAMILIES if f.word.search(text)]
    if words_of and all(S.FAMILY_QUANTITY[f.name] != q_old for f in words_of):
        return ("quantity", "family", "variant", "row")
    q = Q.BY_ID.get(q_old)
    row = prev.get("row")
    if q is None or row is None:
        return ()
    datasets = {d for d, _ in q.tables}
    named = {
        cat.tables[a.dataset].rows[a.index].label
        for a in cat.anchors(message)
        if a.dataset in datasets
    }
    if q.row_filter:
        named = {lab for lab in named if q.row_filter in lab}
    return ("row",) if named - {row} else ()


def deterministic_only(  # noqa: PLR0913, PLR0917
    det: S.Extraction,
    variant: str | None,
    reason: str,
    cat: Catalogue,
    row: str | None = None,
    cleared: tuple[str, ...] = (),
) -> Reading:
    """Rule 9: today's reading, unchanged (the AI extraction was rejected or unavailable)."""
    qid = det.quantity.value if det.quantity else None
    vals: dict[str, str | None] = {
        "quantity": qid,
        "city": det.city.value if det.city else None,
        "climate": _det_climate(det, cat, qid),
        "family": det.family.value if det.family else None,
        "variant": variant,
        "row": row,
    }
    fields = {k: _merge(k, None, v, literal=False) for k, v in vals.items()}
    return Reading(
        fields,
        rejected=reason,
        intent=det.intent,
        refers_to_previous=det.refers_to_previous,
        numbers=tuple(n.text for n in det.numbers),
        unresolved_text=det.unresolved_text,
        cleared=cleared,
    )


def det_variant(det: S.Extraction) -> str | None:
    vids = {m.variant_id for m in det.modifiers if m.kind == "variant" and m.variant_id}
    return vids.pop() if len(vids) == 1 else None


def _check_rows(
    rows: tuple[S.Span, ...], message: str, package: Package | None, quantity: str | None
) -> tuple[str | None, str]:
    """The row rule: at most one ref, from this question's package, in the quantity's tables,
    its span written in the message. The label it names; never used on the AI's word alone."""
    if not rows:
        return None, ""
    if len(rows) > 1:
        return None, "row: more than one (the rows are offered, none chosen)"
    ref = rows[0]
    if package is None or ref.value not in package.rows:
        return None, "row: not a row of this question's context"
    dataset, label = package.rows[ref.value]
    q = Q.BY_ID.get(quantity or "")
    if q is None or dataset not in {d for d, _ in q.tables}:
        return None, "row: not a row of the reading's quantity"
    if not grounded(ref.span, message):
        return None, "row: span not in the message"
    return label, ""


def validate(  # noqa: PLR0913, PLR0917
    message: str,
    ai: S.Extraction | None,
    det: S.Extraction,
    cat: Catalogue,
    package: Package | None = None,
    previous: Mapping[str, str] | None = None,
) -> Reading:
    """The validated reading of ``message`` from the AI extraction (``None``: unavailable,
    timed out, unparsable), the deterministic one (read with ``previous``), this question's
    context package and ``previous``: the slots validated before this message (a follow-up is
    checked against the carried quantity and family)."""
    prev = previous or {}
    det_q = det.quantity.value if det.quantity else prev.get("quantity")
    dvar = det_variant(det)
    drow = det_row(message, det, cat, prev.get("quantity"))
    gone = displaced(message, det, cat, prev)

    def fallback(reason: str) -> Reading:
        return deterministic_only(det, dvar, reason, cat, drow, gone)

    if ai is None:
        return fallback("no AI extraction")
    foreign = foreign_numbers(ai, message)
    if foreign:
        return fallback(f"numbers not in the message: {foreign}")
    dropped = dropped_words(ai, message)
    if dropped:
        return fallback(f"words dropped: {dropped}")
    for n in ai.numbers:
        if not grounded(n.text, message):
            return fallback(f"number {n.text!r} not in the message")
    rejections: list[str] = []
    for u in ai.unresolved_text:
        if not grounded(u, message):
            rejections.append(f"unresolved_text {u!r} not in the message")

    def dv(sp: S.Span | None) -> str | None:
        return sp.value if sp else None

    q, why = _check_quantity(ai.quantity, message)
    quantity = _merge(
        "quantity",
        q,
        dv(det.quantity),
        literal=False,
        span=ai.quantity.span if ai.quantity else "",
        reason=why,
        ai_raw=dv(ai.quantity),
    )
    # a follow-up that names no quantity: the carried one (validated earlier) is the context
    carried_q = quantity.status == "absent" and "quantity" not in gone and "quantity" in prev
    qv = quantity.value if quantity.status in ("validated", "proposed") else None
    if carried_q:
        qv = prev["quantity"]
    q_ok = quantity.status == "validated" or carried_q
    c, why_c = _check_city(ai.city, message, cat)
    city = _merge(
        "city", c, dv(det.city), literal=True, reason=why_c, ai_raw=dv(ai.city),
        span=ai.city.span if ai.city else "",
    )  # fmt: skip
    k, why_k = _check_climate(ai.climate, message, cat, qv)
    climate = _merge(
        "climate", k, _det_climate(det, cat, qv), literal=True, reason=why_k,
        ai_raw=dv(ai.climate),
        span=ai.climate.span if ai.climate else "",
    )  # fmt: skip
    f, why_f = _check_family(ai.family, message, qv)
    family = _merge(
        "family", f, dv(det.family), literal=False, reason=why_f, ai_raw=dv(ai.family),
        span=ai.family.span if ai.family else "",
    )  # fmt: skip
    if family.status == "validated" and not q_ok:
        family = FieldResult(
            "family", "proposed", family.value, family.origin, family.span, family.ai,
            family.deterministic, "family: the quantity is not validated",
        )  # fmt: skip
    fv = family.value if family.status in ("validated", "proposed") else None
    pf = prev.get("family")
    carried_f = (
        family.status == "absent" and "family" not in gone and pf is not None
        and S.FAMILY_QUANTITY.get(pf) == qv
    )  # fmt: skip
    if carried_f:
        fv = pf
    f_ok = family.status == "validated" or carried_f
    v, literal, why_v = _check_variants(ai.modifiers, message, fv)
    variant = _merge("variant", v, dvar, literal=literal, reason=why_v)
    if variant.status == "validated" and not f_ok:
        variant = FieldResult(
            "variant", "proposed", variant.value, variant.origin, "", variant.ai,
            variant.deterministic, "variant: the family is not validated",
        )  # fmt: skip
    # a row the AI proposes is used only when the identity index agrees (today's row reading)
    rv, why_r = _check_rows(ai.rows, message, package, qv)
    row = _merge("row", rv, drow if (drow and qv == det_q) else None, literal=False,
                 reason=why_r, span=ai.rows[0].span if ai.rows else "")  # fmt: skip
    if row.status == "validated" and not q_ok:
        row = FieldResult(
            "row", "proposed", row.value, row.origin, row.span, row.ai, row.deterministic,
            "row: the quantity is not validated",
        )  # fmt: skip
    fields = {
        "quantity": quantity,
        "city": city,
        "climate": climate,
        "family": family,
        "variant": variant,
        "row": row,
    }
    rejections += [r for r in (why, why_c, why_k, why_f, why_v, why_r) if r]
    return Reading(
        fields,
        intent=ai.intent,
        refers_to_previous=ai.refers_to_previous,
        numbers=tuple(n.text for n in ai.numbers),
        unresolved_text=ai.unresolved_text,
        field_rejections=tuple(rejections),
        cleared=gone,
    )
