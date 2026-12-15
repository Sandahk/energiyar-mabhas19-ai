"""Shadow experiment CLI (production untouched; records under ``data/interpret/``, never
committed).

``python -m mabhas19.interpret.shadow freeze``
    checks the frozen set (``eval/interpret/shadow1.yaml``: ids, strata, gold in the closed
    vocabularies) and writes ``shadow1_manifest.yaml`` once (set sha256, prompt hash, schema
    version, thresholds). An existing manifest is never re-frozen. No network.
``python -m mabhas19.interpret.shadow baseline``
    today's deterministic reader over the set, scored. No network.
``python -m mabhas19.interpret.shadow run --provider cloudflare --model M --allow-external
--free-plan-confirmed [--no-json-mode] [--max-calls N]`` / ``--provider ollama --model M
--allow-local``
    one extractor call per turn not yet recorded (a recorded turn is never called again);
    refuses unless the manifest verifies. Shadow only.
``python -m mabhas19.interpret.shadow score --records PATH``
    re-validates the stored outputs and applies the frozen decision rule. No network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from mabhas19.core.paths import DATA_DIR, EVAL_DIR
from mabhas19.interpret import deterministic as D
from mabhas19.interpret import metrics as M
from mabhas19.interpret import prompt as P
from mabhas19.interpret import schema as S
from mabhas19.interpret.providers import Ledger, ProviderResult, QuotaError, Recorder
from mabhas19.interpret.state import ConversationState, apply
from mabhas19.interpret.validate import FIELDS, Catalogue, Reading, validate

SET = EVAL_DIR / "interpret" / "shadow1.yaml"
MANIFEST = EVAL_DIR / "interpret" / "shadow1_manifest.yaml"
RUN_DIR = DATA_DIR / "interpret" / "shadow1"
LEDGER = DATA_DIR / "interpret" / "ledger.json"
STRATA = (
    "colloquial",
    "spelling",
    "multi_word_city",
    "information_given",
    "family_word",
    "ambiguity",
    "unsupported",
    "quantity_trap",
    "dialogue",
    "control",
)
INTENT_GOLD = frozenset(S.INTENTS)


class SetError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    text: str
    gold: dict[str, Any]


@dataclass(frozen=True)
class Case:
    id: str
    stratum: str
    turns: tuple[Turn, ...]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_set(path: Path, cat: Catalogue) -> list[Case]:
    """The frozen cases; :class:`SetError` for any gold outside the closed vocabularies."""
    data = yaml.safe_load(path.read_text("utf-8"))
    cases, seen = [], set()
    for c in data["cases"]:
        cid, stratum = str(c["id"]), str(c["stratum"])
        if cid in seen:
            raise SetError(f"{cid}: duplicate id")
        seen.add(cid)
        if stratum not in STRATA:
            raise SetError(f"{cid}: unknown stratum {stratum!r}")
        turns = []
        for t in c["turns"]:
            gold = dict(t.get("gold") or {})
            unknown = set(gold) - {*FIELDS, "intent"}
            if unknown:
                raise SetError(f"{cid}: unknown gold fields {sorted(unknown)}")
            used = {k: gold.get(k) for k in FIELDS}
            bad = M.invalid_fields(used, cat)
            if bad:
                raise SetError(f"{cid}: gold outside the catalogues: {bad}")
            if gold.get("intent") is not None and gold["intent"] not in INTENT_GOLD:
                raise SetError(f"{cid}: intent {gold['intent']!r}")
            turns.append(Turn(str(t["text"]), gold))
        cases.append(Case(cid, stratum, tuple(turns)))
    return cases


def manifest_frozen(cat: Catalogue) -> bool:
    """The manifest exists and still matches the set, prompt and schema."""
    if not MANIFEST.exists() or not SET.exists():
        return False
    m = yaml.safe_load(MANIFEST.read_text("utf-8"))
    return bool(
        m.get("frozen")
        and m.get("set_sha256") == sha256(SET)
        and m.get("prompt_hash") == P.prompt_hash()
        and m.get("schema_version") == S.SCHEMA_VERSION
        and load_set(SET, cat)
    )


def freeze(cat: Catalogue) -> dict[str, Any]:
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists: a frozen manifest is never re-frozen")
    if not SET.exists():
        raise SystemExit(f"{SET} does not exist yet (authored separately, then frozen)")
    cases = load_set(SET, cat)
    manifest = {
        "name": "shadow1",
        "frozen": True,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "set_sha256": sha256(SET),
        "cases": len(cases),
        "turns": sum(len(c.turns) for c in cases),
        "prompt_version": P.PROMPT_VERSION,
        "prompt_hash": P.prompt_hash(),
        "schema_version": S.SCHEMA_VERSION,
        "thresholds": M.THRESHOLDS,
        "providers": {
            "cloudflare": "free plan only; models from interpret.providers.cloudflare.APPROVED",
            "ollama": "local only",
        },
    }
    MANIFEST.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), "utf-8")
    return manifest


Extract = Callable[[str, dict[str, str]], ProviderResult | None]


def run_cases(cases: list[Case], cat: Catalogue, extract: Extract | None) -> Iterator[M.TurnScore]:
    """Every turn of every case through (extractor ->) validator -> state, scored."""
    for case in cases:
        state = ConversationState()
        for i, turn in enumerate(case.turns, 1):
            det = D.read(turn.text, cat)
            result = extract(turn.text, state.engine_slots()) if extract else None
            ai, failed, latency = None, False, None
            if result is not None:
                latency = result.latency_s
                if result.raw is None:
                    failed = True
                else:
                    try:
                        ai = S.parse(result.raw)
                    except S.ParseError:
                        ai = None
            reading: Reading = validate(turn.text, ai, det, cat)
            state = apply(state, reading)
            yield M.score_turn(
                case.id, i, case.stratum, state, turn.gold, cat,
                rejected=reading.rejected if extract else "", latency_s=latency, failed=failed,
            )  # fmt: skip


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model).strip("_")


def _recorded(rec: Recorder, key: str) -> ProviderResult | None:
    r = rec.get(key)
    if r is None:
        return None
    return ProviderResult(r.get("raw"), float(r.get("latency_s") or 0), int(r.get("status") or 0),
                          dict(r.get("usage") or {}), str(r.get("error") or ""))  # fmt: skip


def _record(r: ProviderResult) -> dict[str, Any]:
    return {
        "raw": r.raw,
        "latency_s": r.latency_s,
        "status": r.status,
        "usage": r.usage,
        "error": r.error,
    }


def _catalogue() -> Catalogue:
    from mabhas19.api.engine import load_engine  # noqa: PLC0415

    return Catalogue.from_store(load_engine("hybrid").store)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(prog="mabhas19.interpret.shadow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("baseline")
    run = sub.add_parser("run")
    run.add_argument("--provider", choices=("cloudflare", "ollama"), required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--allow-external", action="store_true")
    run.add_argument("--allow-local", action="store_true")
    run.add_argument("--free-plan-confirmed", action="store_true")
    run.add_argument("--no-json-mode", action="store_true")
    run.add_argument("--max-calls", type=int, default=200)
    run.add_argument("--max-calls-per-day", type=int, default=400)
    score = sub.add_parser("score")
    score.add_argument("--records", type=Path, required=True)
    args = ap.parse_args(argv)
    cat = _catalogue()
    if args.cmd == "freeze":
        print(json.dumps(freeze(cat), ensure_ascii=False, indent=1))
        return 0
    if not manifest_frozen(cat):
        print("the shadow manifest is missing or does not match the set / prompt / schema")
        return 2
    cases = load_set(SET, cat)
    det_report = M.report(run_cases(cases, cat, None))
    if args.cmd == "baseline":
        print(json.dumps(det_report.to_dict(), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "run":
        from mabhas19.interpret.providers import cloudflare as CF  # noqa: PLC0415
        from mabhas19.interpret.providers import ollama as OL  # noqa: PLC0415

        extractor: Any
        if args.provider == "cloudflare":
            ledger = Ledger(LEDGER, args.max_calls_per_day, args.max_calls)
            extractor = CF.CloudflareExtractor(
                CF.Settings(args.model, json_mode=not args.no_json_mode),
                allow_external=args.allow_external,
                manifest_frozen=True,
                free_plan_confirmed=args.free_plan_confirmed,
                ledger=ledger,
            )
        else:
            extractor = OL.OllamaExtractor(OL.Settings(args.model), allow_local=args.allow_local)
        path = RUN_DIR / f"{args.provider}_{_safe(args.model)}.jsonl"
        rec = Recorder(path)
        calls = 0
        try:
            for case in cases:
                state = ConversationState()
                for i, turn in enumerate(case.turns, 1):
                    key = f"{case.id}#{i}"
                    if rec.get(key) is None:
                        r = extractor.extract(turn.text, state.engine_slots())
                        calls += 1
                        rec.put(key, _record(r))
                    stored = _recorded(rec, key)
                    ai = None
                    if stored is not None and stored.raw is not None:
                        try:
                            ai = S.parse(stored.raw)
                        except S.ParseError:
                            ai = None
                    state = apply(state, validate(turn.text, ai, D.read(turn.text, cat), cat))
        except QuotaError as exc:
            print(f"stopped: {exc} (recorded turns are kept; continue after 00:00 UTC)")
        print(f"{calls} calls; records: {path}")
        return 0
    rec = Recorder(args.records)
    keyed: dict[str, ProviderResult | None] = {}
    for case in cases:
        for i, _ in enumerate(case.turns, 1):
            keyed[f"{case.id}#{i}"] = _recorded(rec, f"{case.id}#{i}")
    missing = [k for k, v in keyed.items() if v is None]
    if missing:
        print(f"{len(missing)} turns not recorded (e.g. {missing[:5]}): run first")
        return 2
    order = iter(keyed.values())

    def from_records(text: str, previous: dict[str, str]) -> ProviderResult | None:
        return next(order)

    ai_report = M.report(run_cases(cases, cat, from_records))
    frozen = yaml.safe_load(MANIFEST.read_text("utf-8"))["thresholds"]  # never the live ones
    fails = M.check(ai_report, det_report, frozen)
    print(json.dumps({"ai": ai_report.to_dict(), "deterministic": det_report.to_dict(),
                      "decision": "PASS" if not fails else "FAIL", "failed": fails},
                     ensure_ascii=False, indent=1))  # fmt: skip
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
