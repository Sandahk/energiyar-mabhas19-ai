"""The certified vocabularies the interpretation layer checks against, built once from the store:
certified city names, printed climate codes per table, and the printed rows of every table of the
10 quantities with their record ids and the identity index that says which rows a text names.

Nothing here holds a value: a printed row is its label, its record ids and the table it belongs
to. Rows are never merged: one entry per printed label per table (Appendix 7: per record).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mabhas19.api import quantities as Q
from mabhas19.api.cities import catalogue as city_catalogue
from mabhas19.api.cities import city_key
from mabhas19.generation import options as O
from mabhas19.retrieval.identity import IdentityIndex, build_indexes, query_tokens
from mabhas19.retrieval.schema import APP03, APP07
from mabhas19.text.normalize import normalize_for_search

if TYPE_CHECKING:
    from mabhas19.retrieval.structured import StructuredStore

CLIMATE = "climate_class"


@dataclass(frozen=True)
class PrintedRow:
    label: str  # as printed
    records: tuple[str, ...]  # curated record ids (identity-index keys first)
    group: str = ""  # Appendix 7: the printed category the row belongs to
    issues: tuple[str, ...] = ()  # open source issues on its records (curated/source_issues.yaml)


@dataclass(frozen=True)
class TableRows:
    dataset: str
    title: str
    row_field: str
    climate_columns: tuple[str, ...]
    rows: tuple[PrintedRow, ...]


@dataclass(frozen=True)
class Anchor:
    """How a text names one printed row (identity index): ``exact`` or ``head_only``."""

    dataset: str
    index: int  # position in TableRows.rows
    status: str
    head: str | None
    words: tuple[str, ...]


def _issues(store: StructuredStore, records: list[dict[str, Any]], key: str) -> tuple[str, ...]:
    out: list[str] = []
    for r in records:
        for i in store._issues_of(str(r[key]), r.get("source_issue_refs") or []):
            if i not in out:
                out.append(i)
    return tuple(out)


def _rows(store: StructuredStore, dataset: str, row_field: str) -> tuple[PrintedRow, ...]:
    if dataset == APP03:
        return tuple(
            PrintedRow(str(o.get("label") or ""), (str(o["id"]),), "", _issues(store, [o], "id"))
            for o in store.occupancies.values()
        )
    if dataset == APP07:
        return tuple(
            PrintedRow(
                str(r.get("display_name") or ""),
                (str(r["id"]),),
                str((r.get("category") or {}).get("text") or ""),
                _issues(store, [r], "id"),
            )
            for r in store.app07
        )
    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in store.main[dataset].records:
        by_label.setdefault(O.main_row_label(dataset, r), []).append(r)
    printed = O.printed_options(store, dataset, row_field)
    return tuple(
        PrintedRow(
            lab,
            tuple(str(r["record_id"]) for r in by_label.get(lab, [])),
            "",
            _issues(store, by_label.get(lab, []), "record_id"),
        )
        for lab in printed
    )


@dataclass(frozen=True)
class Catalogue:
    """Certified cities, printed climate codes and printed rows (built from the store once)."""

    city_names: Mapping[str, str]  # catalogue key -> printed name
    climate_codes: Mapping[str, frozenset[str]]  # climate table -> printed codes
    tables: Mapping[str, TableRows] = field(default_factory=dict)
    city_records: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    indexes: Mapping[str, IdentityIndex] = field(default_factory=dict, compare=False)

    @property
    def city_keys(self) -> frozenset[str]:
        return frozenset(self.city_names)

    @classmethod
    def from_store(cls, store: StructuredStore) -> Catalogue:
        climate = {q.climate_table for q in Q.QUANTITIES if q.climate_table}
        tables: dict[str, TableRows] = {}
        for q in Q.QUANTITIES:
            for dataset, row_field in q.tables:
                if dataset in tables:
                    continue
                schema = store.schemas[dataset]
                tables[dataset] = TableRows(
                    dataset,
                    schema.title,
                    row_field,
                    tuple(O.printed_options(store, dataset, CLIMATE)),
                    _rows(store, dataset, row_field),
                )
        entries = city_catalogue(store)
        places: dict[str, tuple[tuple[str, str], ...]] = {}
        for e in entries:
            recs = store.places.get(normalize_for_search(e.name)) or store.places.get(e.key) or []
            places[e.key] = tuple(
                (ds, str(r.get("id") or r.get("record_id") or "")) for ds, r in recs
            )
        indexes = build_indexes(store)
        return cls(
            {e.key: e.name for e in entries},
            {t: frozenset(O.printed_options(store, t, CLIMATE)) for t in sorted(climate)},
            tables,
            places,
            {d: indexes[d] for d in tables if d in indexes},
        )

    def codes_for(self, quantity_id: str | None) -> frozenset[str]:
        q = Q.BY_ID.get(quantity_id or "")
        if q is not None and q.climate_table:
            return self.climate_codes.get(q.climate_table, frozenset())
        return frozenset().union(*self.climate_codes.values())

    def anchors(self, message: str) -> list[Anchor]:
        """Every printed row the message names, by the identity index (source-exact; never
        fuzzy). A row identified by a printed numeric condition only is not named by words and
        is never an anchor."""
        tokens = query_tokens(normalize_for_search(message))
        out: list[Anchor] = []
        for dataset, t in self.tables.items():
            idx = self.indexes.get(dataset)
            if idx is None:
                continue
            for i, row in enumerate(t.rows):
                best: Any = None
                for rid in row.records:
                    if rid not in idx.by_row:
                        continue
                    n = idx.named(rid, tokens)
                    if n.status == "none" or not n.words:
                        continue
                    if best is None or (n.status == "exact" and best.status != "exact"):
                        best = n
                    if n.status == "exact":
                        break
                if best is not None:
                    out.append(Anchor(dataset, i, best.status, best.head, tuple(best.words)))
        return out

    def exact_row(self, message: str, quantity_id: str | None) -> str | None:
        """The one printed row of the quantity's tables the message names exactly (else
        ``None``): today's deterministic row reading."""
        q = Q.BY_ID.get(quantity_id or "")
        if q is None:
            return None
        datasets = {d for d, _ in q.tables}
        labels = {
            self.tables[a.dataset].rows[a.index].label
            for a in self.anchors(message)
            if a.status == "exact" and a.dataset in datasets
        }
        if q.row_filter:
            labels = {lab for lab in labels if q.row_filter in lab}
        return labels.pop() if len(labels) == 1 else None

    def row_labels(self, quantity_id: str | None) -> frozenset[str]:
        q = Q.BY_ID.get(quantity_id or "")
        if q is None:
            return frozenset()
        return frozenset(r.label for d, _ in q.tables for r in self.tables[d].rows if r.label)


def city_name(cat: Catalogue, text: str) -> str | None:
    return cat.city_names.get(city_key(text))
