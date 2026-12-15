"""Today's deterministic reader in the extraction schema, the isolation of the shadow package,
and the shadow runner end to end with an in-process fake extractor (no network)."""

from __future__ import annotations

import ast
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.unit.test_natural1 import _engine

from mabhas19.interpret import deterministic as D
from mabhas19.interpret import metrics as M
from mabhas19.interpret import shadow as SH
from mabhas19.interpret.providers import ProviderResult
from mabhas19.interpret.validate import Catalogue, validate

SRC = Path(__file__).resolve().parents[2] / "src" / "mabhas19"


@cache
def _cat() -> Catalogue:
    return Catalogue.from_store(_engine().store)


def _used(q: str) -> dict[str, str]:
    return validate(q, None, D.read(q, _cat()), _cat()).used()


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟",
            {"quantity": "u_value", "city": "تهران", "family": "window_u", "variant": "fixed"},
        ),
        (
            "حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در پارس آباد مغان",
            {"quantity": "r_value", "city": "پارس آباد مغان", "family": "wall", "variant": "soil"},
        ),
        ("حداقل R کف مجاور خاک", {"quantity": "r_value", "family": "floor", "variant": "soil"}),
        ("حداکثر SHGC پنجره در کیش", {"quantity": "shgc", "city": "کیش", "family": "window_shgc"}),
        (
            "حداکثر U-Value پنجره ثابت در تهران در اقلیم 4B",
            {
                "quantity": "u_value",
                "city": "تهران",
                "climate": "4B",
                "family": "window_u",
                "variant": "fixed",
            },
        ),
        ("ضریب هدایت حرارتی چوب تبریزی چقدره؟", {"quantity": "lambda"}),  # not the city
        ("عایق دیوار تو تبریز چقدر باید باشه", {"city": "تبریز"}),  # no printed quantity name
        (
            "حداکثر U-Value پنجره ثابت در تهران و تبریز",
            {"quantity": "u_value", "family": "window_u", "variant": "fixed"},
        ),
    ],
)
def test_todays_reading(question: str, expected: dict[str, str]) -> None:
    used = _used(question)
    row = used.pop("row", None)
    assert used == expected
    if row is not None:  # today's row: the one row the identity index says the text names
        assert row in _cat().row_labels(used.get("quantity"))


@pytest.mark.parametrize(
    ("question", "row"),
    [
        (
            "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟",
            "حداکثر ضریب انتقال حرارتی U-Value (W/m2.k) – ثابت",
        ),
        ("حداقل مقاومت حرارتی دیوار خارجی مجاور خاک در تبریز", "دیوار خارجی مجاور خاک"),
        ("حداقل R کف مجاور خاک", "کف مجاور خاک"),
        ("حداقل مقاومت حرارتی دیوار در تبریز", None),  # three wall rows: none named exactly
        ("حداکثر SHGC پنجره در کیش", None),  # bands named by numbers only: never by words
    ],
)
def test_todays_row_reading(question: str, row: str | None) -> None:
    assert _used(question).get("row") == row


def test_a_follow_up_is_marked_as_referring_to_the_previous_question() -> None:
    assert D.read("برای اصفهان چی؟", _cat()).refers_to_previous
    assert not D.read("حداقل مقاومت حرارتی در اصفهان", _cat()).refers_to_previous


def test_unaccounted_words_are_kept_not_dropped() -> None:
    d = D.read("حداکثر U-Value پنجره ثابت آلومینیومی در تهران", _cat())
    assert "الومینیومی" in d.unresolved_text or "آلومینیومی" in d.unresolved_text


# ---------------------------------------------------------------- isolation


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text("utf-8"))
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
    return out


def test_no_production_module_imports_the_shadow_package() -> None:
    bad = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if "interpret" not in p.relative_to(SRC).parts
        and any(m.startswith("mabhas19.interpret") for m in _imports(p))
    ]
    assert bad == []


def test_the_rules_hold_no_city_name() -> None:
    names = set(_cat().city_names.values())
    for mod in ("validate.py", "deterministic.py", "state.py", "schema.py", "metrics.py"):
        tree = ast.parse((SRC / "interpret" / mod).read_text("utf-8"))
        literals = {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        assert not any(name in lit for name in names for lit in literals if len(name) > 2), mod


# ---------------------------------------------------------------- the shadow runner


SET = {
    "cases": [
        {
            "id": "T1",
            "stratum": "information_given",
            "turns": [
                {
                    "text": "پنجره ثابت در تهران چه U-value ای باید داشته باشه؟",
                    "gold": {"intent": "value_lookup", "quantity": "u_value", "city": "تهران",
                             "family": "window_u", "variant": "fixed"},
                }
            ],
        },
        {
            "id": "T2",
            "stratum": "dialogue",
            "turns": [
                {"text": "حداقل مقاومت حرارتی سقف مجاور فضای آزاد در تبریز",
                 "gold": {"quantity": "r_value", "city": "تبریز", "family": "roof_saqf",
                          "variant": "open_air"}},
                {"text": "برای کیش چی؟",
                 "gold": {"quantity": "r_value", "city": "کیش", "family": "roof_saqf",
                          "variant": "open_air"}},
            ],
        },
    ]
}  # fmt: skip


def _write_set(tmp_path: Path, data: dict[str, Any]) -> Path:
    p = tmp_path / "set.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
    return p


def test_the_set_loader_rejects_gold_outside_the_catalogues(tmp_path: Path) -> None:
    bad = json.loads(json.dumps(SET))
    bad["cases"][0]["turns"][0]["gold"]["city"] = "لواسان"
    with pytest.raises(SH.SetError):
        SH.load_set(_write_set(tmp_path, bad), _cat())
    bad = json.loads(json.dumps(SET))
    bad["cases"][0]["stratum"] = "misc"
    with pytest.raises(SH.SetError):
        SH.load_set(_write_set(tmp_path, bad), _cat())


def test_the_runner_scores_the_state_and_a_dialogue_keeps_its_slots(tmp_path: Path) -> None:
    cases = SH.load_set(_write_set(tmp_path, SET), _cat())
    det = M.report(SH.run_cases(cases, _cat(), None))
    assert det.turns == 3
    assert det.per_field["city"]["correct"] == 3
    assert det.per_field["variant"]["correct"] == 3  # carried into the follow-up
    assert det.invalid == 0

    def broken(text: str, previous: dict[str, str], ctx: str | None, key: str) -> ProviderResult:
        return ProviderResult(None, 0.2, 500, error="HTTP 500")  # every call fails

    ai = M.report(SH.run_cases(cases, _cat(), broken))
    assert ai.failed == 3
    assert ai.per_field == det.per_field  # a failed extractor is exactly today's reading
    fails = M.check(ai, det, M.THRESHOLDS)
    assert any("failed calls" in f for f in fails)


def test_the_decision_rule_fails_on_any_wrong_used_value() -> None:
    empty = dict.fromkeys(("city", "climate", "family", "variant", "row"))
    t = M.TurnScore(
        "X",
        1,
        "control",
        {"quantity": "u_value", **empty},
        {"quantity": "r_value", **empty},
        {},
        [],
    )
    r = M.report([t])
    assert r.per_field["quantity"]["wrong"] == 1
    assert any("quantity: 1 wrong" in f for f in M.check(r, r, M.THRESHOLDS))
