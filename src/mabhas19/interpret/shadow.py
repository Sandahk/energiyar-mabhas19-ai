"""Shadow experiment CLI (production untouched; records under ``data/interpret/``, never
committed).

``python -m mabhas19.interpret.shadow freeze``
    checks the frozen set (``eval/interpret/shadow1.yaml``: ids, strata, gold in the closed
    vocabularies) and writes ``shadow1_manifest.yaml`` once (set sha256, prompt hash, schema
    version, thresholds). An existing manifest is never re-frozen. No network.
``python -m mabhas19.interpret.shadow baseline``
    today's deterministic reader over the set, scored. No network.
``python -m mabhas19.interpret.shadow context-audit``
    the context packages of the structured (A), combined (C) and prose (B) arms over the set:
    whether the gold quantity / family / row / city is present, and the package sizes. No model,
    no network.
``python -m mabhas19.interpret.shadow run --provider cloudflare --model M --allow-external
--free-plan-confirmed --arm schema|structured|combined [--no-json-mode] [--max-calls N]`` /
``--provider ollama --model M --allow-local --arm ...``
    one extractor call per turn not yet recorded (a recorded turn is never called again);
    refuses unless the manifest verifies. Shadow only.
``python -m mabhas19.interpret.shadow score --records PATH --arm ARM``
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

from mabhas19.api.cities import city_key
from mabhas19.core.paths import DATA_DIR, EVAL_DIR
from mabhas19.interpret import context as C
from mabhas19.interpret import deterministic as D
from mabhas19.interpret import metrics as M
from mabhas19.interpret import prompt as P
from mabhas19.interpret import schema as S
from mabhas19.interpret.catalogue import Catalogue
from mabhas19.interpret.providers import (
    CallRefusedError,
    Ledger,
    ProviderResult,
    QuotaError,
    Recorder,
)
from mabhas19.interpret.state import STATE_VERSION, ConversationState, apply
from mabhas19.interpret.validate import FIELDS, Reading, validate

SET = EVAL_DIR / "interpret" / "shadow1.yaml"
MANIFEST = EVAL_DIR / "interpret" / "shadow1_manifest.yaml"
RUN_DIR = DATA_DIR / "interpret" / "shadow1"
LEDGER = DATA_DIR / "interpret" / "ledger.json"
SMOKE = DATA_DIR / "interpret" / "smoke.jsonl"  # never scored
# one fixed non-benchmark question (not in the frozen set) for the provider smoke check
SMOKE_TEXT = "حداقل مقاومت حرارتی دیوار خارجی مجاور فضای باز در قزوین چقدر است؟"
NEURONS_PER_DAY = 9000.0  # below the Free plan's 10,000 (00:00 UTC reset)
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
            if gold.get("city"):  # a catalogue entry, written as its key or its printed name
                gold["city"] = cat.city_names[city_key(str(gold["city"]))]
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
        and m.get("context_version") == C.CONTEXT_VERSION
        and m.get("state_version") == STATE_VERSION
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
        "context_version": C.CONTEXT_VERSION,
        "state_version": STATE_VERSION,
        "context_caps": {
            "quantities": C.MAX_QUANTITIES,
            "tables": C.MAX_TABLES,
            "rows": C.MAX_ROWS,
            "small_table": C.SMALL_TABLE,
            "cities": C.MAX_CITIES,
            "snippets": C.MAX_SNIPPETS,
            "snippet_chars": C.SNIPPET_CHARS,
            "chars": C.MAX_CHARS,
        },
        "arms": list(C.ARMS),
        "thresholds": M.THRESHOLDS,
        "providers": {
            "cloudflare": "free plan only; models from interpret.providers.cloudflare.APPROVED",
            "ollama": "local only",
        },
    }
    MANIFEST.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), "utf-8")
    return manifest


Extract = Callable[[str, dict[str, str], str | None, str], ProviderResult | None]


def run_cases(
    cases: list[Case],
    cat: Catalogue,
    extract: Extract | None,
    arm: C.Arm = "schema",
    retriever: Any = None,
) -> Iterator[M.TurnScore]:
    """Every turn of every case through context package -> (extractor ->) validator -> state,
    scored. ``extract(text, previous, context_json, key)``; ``None``: today's reader only."""
    for case in cases:
        state = ConversationState()
        for i, turn in enumerate(case.turns, 1):
            det = D.read(turn.text, cat, state.engine_slots())
            pkg = C.build(turn.text, state.engine_slots(), cat, arm, retriever)
            ctx = pkg.json() if pkg.data else None
            key = f"{case.id}#{i}"
            result = extract(turn.text, state.engine_slots(), ctx, key) if extract else None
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
            reading: Reading = validate(
                turn.text, ai, det, cat, pkg if pkg.data else None, state.engine_slots()
            )
            state = apply(state, reading)
            yield M.score_turn(
                case.id, i, case.stratum, state, turn.gold, cat,
                rejected=reading.rejected if extract else "", latency_s=latency, failed=failed,
                package=pkg if pkg.data else None,
            )  # fmt: skip


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model).strip("_")


def _recorded(rec: Recorder, key: str) -> ProviderResult | None:
    r = rec.get(key)
    if r is None:
        return None
    return ProviderResult(r.get("raw"), float(r.get("latency_s") or 0), int(r.get("status") or 0),
                          dict(r.get("usage") or {}), str(r.get("error") or ""))  # fmt: skip


def _record(r: ProviderResult, context_sha: str) -> dict[str, Any]:
    return {
        "raw": r.raw,
        "latency_s": r.latency_s,
        "status": r.status,
        "usage": r.usage,
        "error": r.error,
        "context_sha256": context_sha,
    }


def _smoke(args: argparse.Namespace, cat: Catalogue, retriever: Any) -> int:
    """One non-benchmark call: authentication, the model in the account's catalogue, a parsed
    extraction, metered tokens / neurons. Recorded under ``SMOKE`` only (never scored)."""
    from mabhas19.interpret.providers import cloudflare as CF  # noqa: PLC0415

    ledger = Ledger(LEDGER, 400, 1, max_neurons_per_day=NEURONS_PER_DAY)
    extractor = CF.CloudflareExtractor(
        CF.Settings(args.model, json_mode=not args.no_json_mode),
        allow_external=args.allow_external,
        manifest_frozen=True,
        free_plan_confirmed=args.free_plan_confirmed,
        ledger=ledger,
    )
    listed = CF.model_listed(args.model)
    print(f"authenticated: yes; model in the account catalogue: {'yes' if listed else 'NO'}")
    if not listed:
        return 2
    pkg = C.build(SMOKE_TEXT, {}, cat, "combined", retriever)
    try:
        r = extractor.extract(SMOKE_TEXT, {}, pkg.json())
    except QuotaError as exc:
        print(f"quota: {exc} (stopped, no retry)")
        return 3
    Recorder(SMOKE).put(datetime.now(UTC).isoformat(timespec="seconds"), _record(r, pkg.sha256))
    parsed = "no output"
    if r.raw is not None:
        try:
            S.parse(r.raw)
            parsed = "ok"
        except S.ParseError as exc:
            parsed = f"parse error: {exc}"
    print(json.dumps({
        "status": r.status, "error": r.error, "json_mode": not args.no_json_mode,
        "extraction": parsed, "latency_s": round(r.latency_s, 2), "usage": r.usage,
        "context_chars": pkg.chars, "neurons_today_estimated": round(ledger.neurons_today(), 1),
    }, ensure_ascii=False, indent=1))  # fmt: skip
    return 0 if parsed == "ok" else 1


def _engine_parts() -> tuple[Catalogue, Any]:
    from mabhas19.api.engine import load_engine  # noqa: PLC0415

    engine = load_engine("hybrid")
    return Catalogue.from_store(engine.store), engine.retriever


def records_path(provider: str, model: str, arm: str) -> Path:
    return RUN_DIR / f"{provider}_{_safe(model)}_{arm}.jsonl"


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911, PLR0912, PLR0915
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(prog="mabhas19.interpret.shadow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("baseline")
    sub.add_parser("context-audit")
    run = sub.add_parser("run")
    run.add_argument("--provider", choices=("cloudflare", "ollama"), required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--arm", choices=("schema", "structured", "combined"), required=True)
    run.add_argument("--allow-external", action="store_true")
    run.add_argument("--allow-local", action="store_true")
    run.add_argument("--free-plan-confirmed", action="store_true")
    run.add_argument("--no-json-mode", action="store_true")
    run.add_argument("--max-calls", type=int, default=200)
    run.add_argument("--max-calls-per-day", type=int, default=400)
    run.add_argument("--max-neurons-per-day", type=float, default=NEURONS_PER_DAY)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--model", required=True)
    smoke.add_argument("--allow-external", action="store_true")
    smoke.add_argument("--free-plan-confirmed", action="store_true")
    smoke.add_argument("--no-json-mode", action="store_true")
    score = sub.add_parser("score")
    score.add_argument("--records", type=Path, required=True)
    score.add_argument("--arm", choices=("schema", "structured", "combined"), required=True)
    score.add_argument("--compare", type=Path, help="schema-only records, for 'context helps'")
    args = ap.parse_args(argv)
    cat, retriever = _engine_parts()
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
    if args.cmd == "context-audit":
        out = {
            arm: M.report(run_cases(cases, cat, None, arm, retriever)).to_dict()
            for arm in ("structured", "combined", "prose")
        }
        print(json.dumps({a: {k: v[k] for k in ("context_present", "chars_mean", "chars_max")}
                          for a, v in out.items()}, ensure_ascii=False, indent=1))  # fmt: skip
        return 0
    if args.cmd == "smoke":
        return _smoke(args, cat, retriever)
    if args.cmd == "run":
        from mabhas19.interpret.providers import cloudflare as CF  # noqa: PLC0415
        from mabhas19.interpret.providers import ollama as OL  # noqa: PLC0415

        extractor: Any
        if args.provider == "cloudflare":
            ledger = Ledger(
                LEDGER, args.max_calls_per_day, args.max_calls,
                max_neurons_per_day=args.max_neurons_per_day,
            )  # fmt: skip
            extractor = CF.CloudflareExtractor(
                CF.Settings(args.model, json_mode=not args.no_json_mode),
                allow_external=args.allow_external,
                manifest_frozen=True,
                free_plan_confirmed=args.free_plan_confirmed,
                ledger=ledger,
            )
        else:
            extractor = OL.OllamaExtractor(OL.Settings(args.model), allow_local=args.allow_local)
        path = records_path(args.provider, args.model, args.arm)
        rec = Recorder(path)
        calls = 0

        def recording(
            text: str, previous: dict[str, str], ctx: str | None, key: str
        ) -> ProviderResult | None:
            nonlocal calls
            if rec.get(key) is None:  # a recorded turn is never called again
                r = extractor.extract(text, previous, ctx)
                calls += 1
                sha = hashlib.sha256((ctx or "").encode("utf-8")).hexdigest()
                rec.put(key, _record(r, sha))
            return _recorded(rec, key)

        try:
            for _ in run_cases(cases, cat, recording, args.arm, retriever):
                pass
        except QuotaError as exc:
            print(f"stopped: {exc} (recorded turns are kept; continue after 00:00 UTC)")
        except CallRefusedError as exc:
            print(f"stopped: {exc} (recorded turns are kept)")
        if args.provider == "cloudflare":
            print(f"neurons today (UTC, estimated): {ledger.neurons_today():.0f}")
        print(f"{calls} calls; records: {path}")
        return 0

    def replay(rec: Recorder) -> Extract:
        def from_records(
            text: str, previous: dict[str, str], ctx: str | None, key: str
        ) -> ProviderResult | None:
            got = _recorded(rec, key)
            if got is None:
                raise SystemExit(f"{key} not recorded: run first")
            stored = (rec.get(key) or {}).get("context_sha256")
            if stored != hashlib.sha256((ctx or "").encode("utf-8")).hexdigest():
                raise SystemExit(f"{key}: the context package changed since the run")
            return got

        return from_records

    ai_report = M.report(run_cases(cases, cat, replay(Recorder(args.records)), args.arm, retriever))
    frozen = yaml.safe_load(MANIFEST.read_text("utf-8"))["thresholds"]  # never the live ones
    fails = M.check(ai_report, det_report, frozen)
    result: dict[str, Any] = {"ai": ai_report.to_dict(), "deterministic": det_report.to_dict()}
    if args.compare is not None:
        base = M.report(run_cases(cases, cat, replay(Recorder(args.compare)), "schema", retriever))
        result["schema_only"] = base.to_dict()
        result["context_helps"] = M.context_helps(ai_report, base, frozen) or "yes"
    result["decision"] = "PASS" if not fails else "FAIL"
    result["failed"] = fails
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
