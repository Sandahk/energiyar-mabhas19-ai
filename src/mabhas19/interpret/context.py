"""The per-question context package the AI interpreter reads (phase 1, design 2026-12-15).

Stages (deterministic; the same message and state give the same package and hash):

S0 state      the validated conversation slots (a city given before stays in context);
S1 catalogue  quantity cue matches (every one), written certified cities;
S2 rows       the identity index over the tables of the 10 quantities: rows the message names
              (``exact`` / ``head_only``; never fuzzy, never a row named by a number alone);
S3 tables     tables of the state quantity, then the S1 quantities, then the quantities whose
              tables hold an exact, then a head-only S2 row (at most 3 quantities, 3 tables);
S4 rows       a table of at most ``SMALL_TABLE`` rows: all of them; a larger table: its S2
              rows only (exact first);
S5 prose      (``combined`` arm only) the existing hybrid prose ranking, top 2 chunks, only when
              S1-S2 anchor no quantity or a large candidate table has no named row.

Arms: ``schema`` (no package), ``structured`` (S0-S4: option A), ``combined`` (S0-S5: option C),
``prose`` (S0 + cities + S5 always: option B, measured offline only).

Every item carries its source id; rows carry printed labels, record ids and source issues, never
a value cell; a city carries its records, never its climate class (that comes only from the
certified lookup); nothing is merged (one row per printed label per table, one record per
source); nothing is generated (no synonym, gloss or summary).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mabhas19.api import quantities as Q
from mabhas19.api import wording as W
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Anchor, Catalogue
from mabhas19.interpret.deterministic import cities_written

if TYPE_CHECKING:
    from mabhas19.retrieval.hybrid import Retriever

CONTEXT_VERSION = "interpret-context-2"
Arm = Literal["schema", "structured", "combined", "prose"]
ARMS: tuple[Arm, ...] = ("schema", "structured", "combined", "prose")
MAX_QUANTITIES = 3
MAX_TABLES = 3
MAX_ROWS = 40
SMALL_TABLE = 25
MAX_CITIES = 3
MAX_SNIPPETS = 2
SNIPPET_CHARS = 600
MAX_CHARS = 6000


@dataclass(frozen=True)
class Package:
    arm: Arm
    data: dict[str, Any]
    rows: Mapping[str, tuple[str, str]] = field(default_factory=dict)  # ref -> (dataset, label)
    truncated: bool = False

    def json(self) -> str:
        return json.dumps(self.data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.json().encode("utf-8")).hexdigest()

    @property
    def chars(self) -> int:
        return len(self.json())

    def quantity_ids(self) -> list[str]:
        return [q["id"] for q in self.data.get("quantities", [])]

    def family_ids(self) -> list[str]:
        return [f["id"] for f in self.data.get("families", [])]

    def row_labels(self) -> list[str]:
        return [label for _, label in self.rows.values()]

    def city_names(self) -> list[str]:
        return [c["name"] for c in self.data.get("cities", [])]


EMPTY = Package("schema", {})


def _cue_quantities(text: str) -> list[str]:
    t = W.letters(text)
    return [q.id for q in Q.QUANTITIES if q.spans(t)]


def _anchor_quantities(anchors: list[Anchor]) -> list[str]:
    out: list[str] = []
    for status in ("exact", "head_only"):
        datasets = {a.dataset for a in anchors if a.status == status}
        out += [
            q.id
            for q in Q.QUANTITIES
            if any(d in datasets for d, _ in q.tables) and q.id not in out
        ]
    return out


def _unique(xs: list[str]) -> list[str]:
    return list(dict.fromkeys(xs))


def build(  # noqa: PLR0912
    message: str,
    state: Mapping[str, str],
    cat: Catalogue,
    arm: Arm,
    retriever: Retriever | None = None,
) -> Package:
    """The context package of one message (``EMPTY`` for the schema-only arm)."""
    if arm == "schema":
        return EMPTY
    data: dict[str, Any] = {
        "context_version": CONTEXT_VERSION,
        "state": dict(sorted(state.items())),
    }
    # S1 cities: written ones, then the state's (records only; no climate class)
    names = [name for _, name in cities_written(message, cat)]
    if state.get("city"):
        names.append(state["city"])
    cities = []
    keys = {name: k for k, name in cat.city_names.items()}
    for name in _unique(names)[:MAX_CITIES]:
        recs = cat.city_records.get(keys.get(name, ""), ())
        cities.append({"name": name, "records": [{"dataset": d, "id": i} for d, i in recs]})
    data["cities"] = cities
    rows_out: list[dict[str, Any]] = []
    refs: dict[str, tuple[str, str]] = {}
    anchors = cat.anchors(message) if arm != "prose" else []
    cue = _cue_quantities(message)
    if arm != "prose":
        quantities = _unique(
            ([state["quantity"]] if state.get("quantity") else [])
            + cue
            + _anchor_quantities(anchors)
        )[:MAX_QUANTITIES]
        datasets = _unique([d for qid in quantities for d, _ in Q.BY_ID[qid].tables])[:MAX_TABLES]
        data["quantities"] = [
            {
                "id": qid,
                "printed_name": Q.CANONICAL[qid],
                "tables": [
                    f"T{datasets.index(d) + 1}" for d, _ in Q.BY_ID[qid].tables if d in datasets
                ],
                "source": f"quantity:{qid}",
            }
            for qid in quantities
        ]
        tables_out = []
        for ti, dataset in enumerate(datasets, 1):
            t = cat.tables[dataset]
            tables_out.append(
                {
                    "ref": f"T{ti}",
                    "dataset": dataset,
                    "title": t.title,
                    "row_field": t.row_field,
                    "climate_columns": list(t.climate_columns),
                    "source": f"schema:{dataset}",
                }
            )
            named = {a.index: a for a in anchors if a.dataset == dataset}
            if len(t.rows) <= SMALL_TABLE:
                picks = list(range(len(t.rows)))
            else:
                picks = [i for i, a in named.items() if a.status == "exact"]
                picks += [i for i, a in named.items() if a.status != "exact"]
                picks = picks[:SMALL_TABLE]
            for i in picks:
                row = t.rows[i]
                ref = f"T{ti}.r{i + 1}"
                item: dict[str, Any] = {
                    "ref": ref,
                    "label": row.label,
                    "records": list(row.records[:3]),
                    "anchor": named[i].status if i in named else "none",
                }
                if row.group:
                    item["group"] = row.group
                if row.issues:
                    item["issues"] = list(row.issues)
                rows_out.append(item)
                refs[ref] = (dataset, row.label)
        data["tables"] = tables_out
        data["rows"] = rows_out
        label_ref = {(d, lab): ref for ref, (d, lab) in refs.items()}
        data["families"] = [
            {
                "id": f.name,
                "word": f.shown,
                "quantity": S.FAMILY_QUANTITY[f.name],
                "rows": [label_ref[(f.dataset, r)] for r in f.rows if (f.dataset, r) in label_ref],
                "variants": [
                    {"id": v.id, "row": label_ref[(f.dataset, v.row)]}
                    for v in S.VARIANTS[f.name]
                    if (f.dataset, v.row) in label_ref
                ],
                "source": f"family:{f.name}",
            }
            for f in W.FAMILIES
            if f.dataset in datasets and S.FAMILY_QUANTITY[f.name] in quantities
        ]
        needs_prose = not quantities or any(
            len(cat.tables[d].rows) > SMALL_TABLE and not any(a.dataset == d for a in anchors)
            for d in datasets
        )
    else:
        needs_prose = True
    snippets = []
    if retriever is not None and (arm == "prose" or (arm == "combined" and needs_prose)):
        for hit in retriever.rank_prose(message, MAX_SNIPPETS):
            snippets.append(
                {
                    "chunk": hit.chunk_id,
                    "blocks": list(hit.block_ids),
                    "pages": list(hit.pdf_pages),
                    "text": hit.text[:SNIPPET_CHARS],
                }
            )
    data["snippets"] = snippets
    pkg = Package(arm, data, refs)
    return _fit(pkg)


def _fit(pkg: Package) -> Package:
    """Cut to ``MAX_CHARS`` in rank order: snippets last-first, then rows last-first, then the
    row total to ``MAX_ROWS``."""
    data = json.loads(json.dumps(pkg.data, ensure_ascii=False))
    refs = dict(pkg.rows)
    truncated = False
    while len(data.get("rows", [])) > MAX_ROWS:
        refs.pop(data["rows"].pop()["ref"], None)
        truncated = True

    def size() -> int:
        return len(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    if truncated:
        data["truncated"] = True
    # the flag is part of the package: measured with it, so a cut package still fits
    while size() > MAX_CHARS and data.get("snippets"):
        data["snippets"].pop()
        truncated = data["truncated"] = True
    while size() > MAX_CHARS and data.get("rows"):
        refs.pop(data["rows"].pop()["ref"], None)
        truncated = data["truncated"] = True
    if truncated:
        kept = set(refs)
        for f in data.get("families", []):
            f["rows"] = [r for r in f["rows"] if r in kept]
            f["variants"] = [v for v in f["variants"] if v["row"] in kept]
    return Package(pkg.arm, data, refs, truncated)
