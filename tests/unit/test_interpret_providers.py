"""Extractor providers (shadow phase): every guard holds before a call, credentials never leave
the request header, quota errors stop the run. In-process fake transports only: no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mabhas19.interpret import schema as S
from mabhas19.interpret.providers import CallRefusedError, Ledger, QuotaError, Recorder
from mabhas19.interpret.providers import cloudflare as CF
from mabhas19.interpret.providers import ollama as OL

ENV = {"CLOUDFLARE_ACCOUNT_ID": "acct-test", "CLOUDFLARE_API_TOKEN": "tok-test-secret"}
MODEL = "@cf/google/gemma-4-26b-a4b-it"


class Fake:
    def __init__(self, status: int = 200, payload: Any = None) -> None:
        self.status, self.payload = status, payload
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> tuple[int, Any]:
        self.calls.append((url, headers, body))
        return self.status, self.payload


def _cf(fake: Fake, ledger: Ledger | None = None, **over: Any) -> CF.CloudflareExtractor:
    kw: dict[str, Any] = {
        "allow_external": True,
        "manifest_frozen": True,
        "free_plan_confirmed": True,
        "ledger": ledger or Ledger(None, 10, 10),
        "env": ENV,
        "transport": fake,
    }
    kw.update(over)
    return CF.CloudflareExtractor(CF.Settings(kw.pop("model", MODEL)), **kw)


@pytest.mark.parametrize(
    "over",
    [
        {"allow_external": False},
        {"manifest_frozen": False},
        {"free_plan_confirmed": False},
        {"env": {"CLOUDFLARE_ACCOUNT_ID": "acct-test"}},  # no token
        {"model": "@cf/moonshotai/kimi-k2.6"},  # needs Workers Paid: never approved
    ],
)
def test_no_call_without_every_guard(over: dict[str, Any]) -> None:
    fake = Fake()
    with pytest.raises(CallRefusedError):
        _cf(fake, **over)
    assert fake.calls == []


def test_a_call_sends_the_schema_and_keeps_the_token_in_the_header() -> None:
    out = {"intent": "unclear", "quantity": {"id": None, "span": ""}}
    fake = Fake(200, {"success": True, "result": {"response": out, "usage": {"prompt_tokens": 9}}})
    r = _cf(fake).extract("سلام")
    url, headers, body = fake.calls[0]
    assert url.endswith(f"/accounts/acct-test/ai/run/{MODEL}")
    assert headers == {"Authorization": "Bearer tok-test-secret"}
    assert "tok-test-secret" not in json.dumps(body, ensure_ascii=False)
    assert body["response_format"] == {"type": "json_schema", "json_schema": S.JSON_SCHEMA}
    assert r.raw == out
    assert r.usage == {"prompt_tokens": 9}


def test_without_json_mode_the_schema_goes_in_the_prompt() -> None:
    fake = Fake(200, {"success": True, "result": {"response": "{}"}})
    ex = CF.CloudflareExtractor(
        CF.Settings(MODEL, json_mode=False),
        allow_external=True, manifest_frozen=True, free_plan_confirmed=True,
        ledger=Ledger(None, 10, 10), env=ENV, transport=fake,
    )  # fmt: skip
    ex.extract("سلام")
    body = fake.calls[0][2]
    assert "response_format" not in body
    assert "JSON schema" in body["messages"][0]["content"]


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (429, {}),
        (
            400,
            {
                "success": False,
                "errors": [
                    {"message": "you have used up your daily free allocation of 10,000 neurons"}
                ],
            },
        ),
    ],
)
def test_a_quota_error_stops_the_run(status: int, payload: Any) -> None:
    with pytest.raises(QuotaError):
        _cf(Fake(status, payload)).extract("سلام")


def test_other_errors_are_a_failed_call_not_an_exception() -> None:
    r = _cf(Fake(500, {"success": False, "errors": [{"message": "internal"}]})).extract("x")
    assert r.raw is None
    assert r.error == "internal"


def test_the_caps_are_enforced(tmp_path: Path) -> None:
    fake = Fake(200, {"success": True, "result": {"response": "{}"}})
    ledger = Ledger(tmp_path / "ledger.json", max_per_day=3, max_per_run=2)
    ex = _cf(fake, ledger)
    ex.extract("a")
    ex.extract("b")
    with pytest.raises(CallRefusedError, match="run"):
        ex.extract("c")
    ex2 = _cf(fake, Ledger(tmp_path / "ledger.json", max_per_day=3, max_per_run=5))
    ex2.extract("d")
    with pytest.raises(CallRefusedError, match="today"):
        ex2.extract("e")
    assert len(fake.calls) == 3


def test_ollama_is_local_only() -> None:
    with pytest.raises(CallRefusedError):
        OL.OllamaExtractor(OL.Settings("qwen3:4b"))
    with pytest.raises(CallRefusedError):
        OL.OllamaExtractor(
            OL.Settings("qwen3:4b", host="http://example.com:11434"), allow_local=True
        )
    fake = Fake(200, {"message": {"content": "{}"}, "prompt_eval_count": 5, "eval_count": 2})
    r = OL.OllamaExtractor(OL.Settings("qwen3:4b"), allow_local=True, transport=fake).extract("x")
    assert fake.calls[0][0] == "http://localhost:11434/api/chat"
    assert fake.calls[0][2]["format"] == S.JSON_SCHEMA
    assert r.raw == "{}"
    assert r.usage == {"prompt_tokens": 5, "completion_tokens": 2}


def test_the_recorder_replays_and_never_records_twice(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "r.jsonl")
    rec.put("A#1", {"raw": "{}", "latency_s": 1.0})
    again = Recorder(tmp_path / "r.jsonl")
    assert again.get("A#1") == {"key": "A#1", "raw": "{}", "latency_s": 1.0}
    assert again.get("A#2") is None
