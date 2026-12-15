"""Today's deterministic understanding, mapped to the extraction schema (the second reader, and
the baseline the shadow experiment compares the AI against).

Built only from the production vocabularies (:mod:`mabhas19.api.quantities` cue phrases and
climate-code pattern, :mod:`mabhas19.api.wording` families, the certified city catalogue); it
calls no engine and reads no table value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W
from mabhas19.api.cities import city_key
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Catalogue
from mabhas19.interpret.validate import FILLERS, norm, words

MAX_CITY_WORDS = 3
_FOLLOW = re.compile(r"^(?:و\s+)?(?:برای|واسه|در|تو|توی)?\s*\S+(?:\s+\S+){0,2}\s+(?:چی|چطور)$")


def _quantity(text: str) -> S.Span | None:
    found = [(q, q.spans(text)) for q in Q.QUANTITIES]
    found = [(q, sp) for q, sp in found if sp]
    if len(found) != 1:
        return None
    q, spans = found[0]
    start, end = min(spans)
    return S.Span(q.id, text[start:end])


def cities_written(text: str, cat: Catalogue) -> list[tuple[str, str]]:
    """Whole certified names written in ``text`` (longest first, as the orchestration reads),
    as (written phrase, printed catalogue name)."""
    ws = [w for w in words(text) if not w[0].isdigit()]
    out: list[tuple[str, str]] = []
    for n in range(MAX_CITY_WORDS, 0, -1):
        for i in range(len(ws) - n + 1):
            phrase = " ".join(ws[i : i + n])
            name = cat.city_names.get(city_key(phrase))
            if name is not None and not any(phrase in p for p, _ in out):
                out.append((phrase, name))
    return out


def _family(text: str, quantity: str | None) -> W.Family | None:
    """The one family whose word and quantity cue are written (its exclusions ignored: a written
    variant word such as «ثابت» names the row inside the family)."""
    found = [
        f
        for f in W.FAMILIES
        if f.word.search(text) and f.cue.search(text) and S.FAMILY_QUANTITY[f.name] == quantity
    ]
    # «سقف» and «بام» are two families with the same rows: one word only
    return found[0] if len(found) == 1 else None


def family_word(text: str, quantity: str | None) -> W.Family | None:
    """In a follow-up about a carried quantity: the one family of that quantity whose element
    word is written (the quantity itself is not repeated, so no cue is needed)."""
    found = [f for f in W.FAMILIES if f.word.search(text) and S.FAMILY_QUANTITY[f.name] == quantity]
    return found[0] if len(found) == 1 else None


def read(message: str, cat: Catalogue, previous: Mapping[str, str] | None = None) -> S.Extraction:
    """``previous``: the slots validated before this message; a follow-up that names no other
    quantity is read against them (a family word, a variant word of the carried family)."""
    prev = previous or {}
    text = W.letters(message)
    quantity = _quantity(text)
    qid = quantity.value if quantity else None
    cities = cities_written(text, cat)
    city = S.Span(cities[0][1], cities[0][0]) if len(cities) == 1 else None
    codes = sorted({f"{a}{b.upper()}" for a, b in Q._CODE.findall(norm(text))})
    climate = S.Span(codes[0], codes[0]) if len(codes) == 1 else None
    carried_q = prev.get("quantity") if qid in (None, prev.get("quantity")) else None
    fam = _family(text, qid) or (family_word(text, carried_q) if carried_q else None)
    family = None
    modifiers: list[S.Modifier] = []
    if fam is not None:
        m = fam.word.search(text)
        assert m is not None
        family = S.Span(fam.name, m.group(0))
    pf = prev.get("family")
    vfam = fam.name if fam else (pf if pf and S.FAMILY_QUANTITY.get(pf) == carried_q else None)
    if vfam is not None:
        n = norm(text)
        hits = [v for v in S.VARIANTS[vfam] if any(f" {norm(w)} " in f" {n} " for w in v.words)]
        if len(hits) == 1:
            w = next(w for w in hits[0].words if f" {norm(w)} " in f" {n} ")
            modifiers.append(S.Modifier(w, "variant", hits[0].id))
    numbers = tuple(
        S.Number(x) for x in re.findall(r"\d+(?:[./٫]\d+)?", Q._CODE.sub(" ", norm(text)))
    )
    covered = set()
    for t in (
        *(sp.span for sp in (quantity, family) if sp),
        *(p for p, _ in cities),
        *codes,
        *(m.text for m in modifiers),
        # the found row's own printed words («دیوار خارجی مجاور خاک») are accounted for
        *(v.row for m in modifiers if vfam and (v := S.variant(vfam, m.variant_id or ""))),
    ):
        covered |= set(words(t))
    unresolved = tuple(
        w for w in words(text) if w not in FILLERS and w not in covered and not w[0].isdigit()
    )
    if Q.CONCEPT.search(text):
        intent = "explanation"
    elif qid is not None:
        intent = "value_lookup"
    else:
        intent = "unclear"
    return S.Extraction(
        intent=intent,
        quantity=quantity,
        city=city,
        climate=climate,
        family=family,
        modifiers=tuple(modifiers),
        numbers=numbers,
        unresolved_text=unresolved,
        refers_to_previous=qid is None and bool(_FOLLOW.match(norm(text))),
    )
