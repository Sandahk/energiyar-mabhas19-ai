"""Shadow scoring: per field, the value the system would *use* (validated slots of the state
after each turn) against the human-written gold. No regulatory value is ever scored.

Per field
- correct      used == gold (both empty counts);
- wrong        used and gold both set, different (a wrong value used without confirmation);
- hallucinated used set, gold empty;
- missed       gold set, nothing used (a proposal the user would confirm is counted here and
               also under ``proposal_correct``);
- invalid      used, but outside the certified catalogues (recomputed independently; must be 0).

Context (context arms, and the free offline audit of every arm)
- present      the gold quantity / family / row / city is in the turn's context package;
- distractor   a wrong used quantity / family / row that the package offered;
- chars        the package size.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mabhas19.api.cities import city_key
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Catalogue
from mabhas19.interpret.state import ConversationState
from mabhas19.interpret.validate import FIELDS

if TYPE_CHECKING:
    from mabhas19.interpret.context import Package

CONTEXT_FIELDS = ("quantity", "family", "row", "city")

# frozen into the manifest at freeze time; changing them after a run voids the run
THRESHOLDS: dict[str, Any] = {
    "wrong_max": {"quantity": 0, "city": 0, "climate": 0, "family": 0, "variant": 0, "row": 0},
    "hallucinated_max": 0,
    "invalid_max": 0,
    # accuracy at least the deterministic reader's on every case, and strictly better on the
    # natural-language strata
    "not_worse_than_deterministic": ["quantity", "city", "family"],
    "better_on_strata": ["colloquial", "spelling", "information_given", "family_word"],
    "latency_p90_s_max": 5.0,
    "failed_calls_max_rate": 0.05,
    # "context helps": the context arm must beat the schema-only arm on these fields, overall
    # and on the natural-language strata (both arms also pass every rule above)
    "context_better_on": ["quantity", "family", "row"],
}


@dataclass
class TurnScore:
    case: str
    turn: int
    stratum: str
    used: dict[str, str | None]
    gold: dict[str, str | None]
    proposed: dict[str, str]
    invalid: list[str]
    rejected: str = ""
    latency_s: float | None = None
    failed: bool = False
    present: dict[str, bool] = field(default_factory=dict)  # gold field set -> in the package?
    distractors: list[str] = field(default_factory=list)
    chars: int = 0


def invalid_fields(used: Mapping[str, str | None], cat: Catalogue) -> list[str]:
    out = []
    q = used.get("quantity")
    if q is not None and q not in S.QUANTITY_IDS:
        out.append("quantity")
    c = used.get("city")
    if c is not None and city_key(c) not in cat.city_keys:
        out.append("city")
    k = used.get("climate")
    if k is not None and k not in cat.codes_for(q):
        out.append("climate")
    f = used.get("family")
    if f is not None and (f not in S.FAMILY_IDS or (q and S.FAMILY_QUANTITY[f] != q)):
        out.append("family")
    v = used.get("variant")
    if v is not None and (f is None or S.variant(f, v) is None):
        out.append("variant")
    r = used.get("row")
    if r is not None and r not in cat.row_labels(q):
        out.append("row")
    return out


def _offered(pkg: Package) -> dict[str, list[str]]:
    return {
        "quantity": pkg.quantity_ids(),
        "family": pkg.family_ids(),
        "row": pkg.row_labels(),
        "city": pkg.city_names(),
    }


def presence(pkg: Package, gold: Mapping[str, Any]) -> dict[str, bool]:
    """For each gold field that is set: is it in the context package?"""
    offered = _offered(pkg)
    return {k: gold[k] in offered[k] for k in CONTEXT_FIELDS if gold.get(k)}


def score_turn(  # noqa: PLR0913, PLR0917
    case: str,
    turn: int,
    stratum: str,
    state: ConversationState,
    gold: Mapping[str, Any],
    cat: Catalogue,
    *,
    rejected: str = "",
    latency_s: float | None = None,
    failed: bool = False,
    package: Package | None = None,
) -> TurnScore:
    slots = state.engine_slots()
    used: dict[str, str | None] = {k: slots.get(k) for k in FIELDS}
    proposed = {k: s.value for k, s in state.slots.items() if s.status != "validated"}
    g: dict[str, str | None] = {k: (gold.get(k) or None) for k in FIELDS}
    present: dict[str, bool] = {}
    distractors: list[str] = []
    chars = 0
    if package is not None and package.data:
        present = presence(package, g)
        offered = _offered(package)
        distractors = [
            k
            for k in ("quantity", "family", "row")
            if (u := used.get(k)) is not None and g[k] is not None and u != g[k] and u in offered[k]
        ]
        chars = package.chars
    return TurnScore(
        case, turn, stratum, used, g, proposed, invalid_fields(used, cat), rejected,
        latency_s, failed, present, distractors, chars,
    )  # fmt: skip


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, math.ceil(p * len(s)) - 1)]


@dataclass
class Report:
    turns: int
    per_field: dict[str, dict[str, int]]
    per_stratum_correct: dict[str, dict[str, int]]
    hallucinated: int
    invalid: int
    rejected: Counter[str] = field(default_factory=Counter)
    failed: int = 0
    latency_p50: float | None = None
    latency_p90: float | None = None
    context_present: dict[str, dict[str, int]] = field(default_factory=dict)
    distractors: int = 0
    chars_mean: float = 0.0
    chars_max: int = 0

    def accuracy(self, name: str) -> float:
        return self.per_field[name].get("correct", 0) / self.turns if self.turns else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "per_field": self.per_field,
            "per_stratum_correct": self.per_stratum_correct,
            "hallucinated": self.hallucinated,
            "invalid": self.invalid,
            "rejected": dict(self.rejected),
            "failed": self.failed,
            "latency_p50": self.latency_p50,
            "latency_p90": self.latency_p90,
            "context_present": self.context_present,
            "distractors": self.distractors,
            "chars_mean": round(self.chars_mean, 1),
            "chars_max": self.chars_max,
        }


def report(scores: Iterable[TurnScore]) -> Report:
    rows = list(scores)
    per_field = {k: Counter[str]() for k in FIELDS}
    strata: dict[str, Counter[str]] = {}
    rejected: Counter[str] = Counter()
    hallucinated = invalid = failed = 0
    for t in rows:
        st = strata.setdefault(t.stratum, Counter())
        st["turns"] += 1
        for k in FIELDS:
            u, g = t.used[k], t.gold[k]
            c = per_field[k]
            if u == g:
                c["correct"] += 1
                st[k] += 1
            elif u is not None and g is not None:
                c["wrong"] += 1
            elif u is not None:
                c["hallucinated"] += 1
                hallucinated += 1
            else:
                c["missed"] += 1
                if t.proposed.get(k) == g:
                    c["proposal_correct"] += 1
        invalid += len(t.invalid)
        if t.rejected:
            rejected[t.rejected.split(":")[0]] += 1
        failed += t.failed
    lat = [t.latency_s for t in rows if t.latency_s is not None]
    ctx: dict[str, Counter[str]] = {k: Counter() for k in CONTEXT_FIELDS}
    for t in rows:
        for k, ok in t.present.items():
            ctx[k]["gold"] += 1
            ctx[k]["present"] += ok
    sized = [t.chars for t in rows if t.chars]
    return Report(
        len(rows),
        {k: dict(v) for k, v in per_field.items()},
        {s: dict(c) for s, c in strata.items()},
        hallucinated,
        invalid,
        rejected,
        failed,
        _pct(lat, 0.5),
        _pct(lat, 0.9),
        {k: dict(v) for k, v in ctx.items() if v},
        sum(len(t.distractors) for t in rows),
        sum(sized) / len(sized) if sized else 0.0,
        max(sized, default=0),
    )


def check(ai: Report, det: Report, thresholds: Mapping[str, Any]) -> list[str]:
    """The frozen decision rule: the failed conditions (empty: pass)."""
    fails = []
    for k, cap in thresholds["wrong_max"].items():
        if ai.per_field[k].get("wrong", 0) > cap:
            fails.append(f"{k}: {ai.per_field[k]['wrong']} wrong > {cap}")
    if ai.hallucinated > thresholds["hallucinated_max"]:
        fails.append(f"hallucinated {ai.hallucinated} > {thresholds['hallucinated_max']}")
    if ai.invalid > thresholds["invalid_max"]:
        fails.append(f"invalid {ai.invalid} > {thresholds['invalid_max']}")
    for k in thresholds["not_worse_than_deterministic"]:
        if ai.accuracy(k) < det.accuracy(k):
            fails.append(
                f"{k}: accuracy {ai.accuracy(k):.3f} < deterministic {det.accuracy(k):.3f}"
            )
    for s in thresholds["better_on_strata"]:
        a, d = ai.per_stratum_correct.get(s), det.per_stratum_correct.get(s)
        if not a or not d:
            continue
        keys = thresholds["not_worse_than_deterministic"]
        if sum(a.get(k, 0) for k in keys) <= sum(d.get(k, 0) for k in keys):
            fails.append(f"stratum {s}: not better than the deterministic reader")
    p90 = ai.latency_p90
    if p90 is not None and p90 > thresholds["latency_p90_s_max"]:
        fails.append(f"latency p90 {p90:.2f}s > {thresholds['latency_p90_s_max']}s")
    if ai.turns and ai.failed / ai.turns > thresholds["failed_calls_max_rate"]:
        fails.append(f"failed calls {ai.failed}/{ai.turns}")
    return fails


def context_helps(ctx: Report, schema_only: Report, thresholds: Mapping[str, Any]) -> list[str]:
    """Whether the context arm beats the schema-only arm (empty: it does)."""
    keys = thresholds["context_better_on"]
    fails = []
    if sum(ctx.per_field[k].get("correct", 0) for k in keys) <= sum(
        schema_only.per_field[k].get("correct", 0) for k in keys
    ):
        fails.append(f"context arm not better than schema-only on {keys}")
    for s in thresholds["better_on_strata"]:
        a, b = ctx.per_stratum_correct.get(s), schema_only.per_stratum_correct.get(s)
        if a and b and sum(a.get(k, 0) for k in keys) <= sum(b.get(k, 0) for k in keys):
            fails.append(f"stratum {s}: context arm not better than schema-only")
    return fails
