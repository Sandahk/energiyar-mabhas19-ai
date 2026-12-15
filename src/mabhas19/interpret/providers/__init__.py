"""Extractor providers and the guards every call passes.

No call is possible unless every guard holds (:func:`authorize`): the run explicitly allows it,
the shadow manifest is frozen and verified, the model is on the provider's approved list, the
credential is present (its value is never printed or stored), and the per-run and per-UTC-day
call caps (:class:`Ledger`) admit one more call. For Cloudflare the operator must also confirm
that the account is on the Workers **Free** plan (past the free allowance it returns an error,
never a bill); the account must never be upgraded to Workers Paid.

A transport is any callable ``post(url, headers, body, timeout) -> (status, json)``; tests pass
an in-process fake, so no test reaches the network.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, Any]]


class CallRefusedError(RuntimeError):
    """A provider call was attempted without every guard holding."""


class QuotaError(RuntimeError):
    """The provider reports its (free) allowance is used up: the run stops."""


@dataclass
class ProviderResult:
    """One extractor call: the raw output (``None``: no output), timing and usage."""

    raw: str | dict[str, Any] | None
    latency_s: float
    status: int
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def credential_present(names: tuple[str, ...], env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return all(bool(e.get(n)) for n in names)


@dataclass
class Ledger:
    """Calls made per UTC day (persisted, so several runs share one daily cap) and per run."""

    path: Path | None
    max_per_day: int
    max_per_run: int
    run_calls: int = 0

    def _load(self) -> dict[str, int]:
        if self.path is None or not self.path.exists():
            return {}
        data = json.loads(self.path.read_text("utf-8"))
        return {str(k): int(v) for k, v in data.items()}

    @staticmethod
    def today() -> str:
        return datetime.now(UTC).date().isoformat()

    def used_today(self) -> int:
        return self._load().get(self.today(), 0)

    def admit(self) -> None:
        if self.run_calls >= self.max_per_run:
            raise CallRefusedError(f"the run's call cap ({self.max_per_run}) is reached")
        if self.used_today() >= self.max_per_day:
            raise CallRefusedError(f"today's call cap ({self.max_per_day}, UTC) is reached")

    def add(self) -> None:
        self.run_calls += 1
        if self.path is None:
            return
        data = self._load()
        data[self.today()] = data.get(self.today(), 0) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, sort_keys=True), "utf-8")


def authorize(  # noqa: PLR0913
    *,
    allow_external: bool,
    manifest_frozen: bool,
    model: str,
    approved: tuple[str, ...],
    credentials: tuple[str, ...],
    env: Mapping[str, str] | None = None,
) -> None:
    if not allow_external:
        raise CallRefusedError("provider calls need --allow-external")
    if not manifest_frozen:
        raise CallRefusedError("the shadow manifest is not frozen and verified")
    if model not in approved:
        raise CallRefusedError(f"model {model!r} is not approved {approved}")
    if credentials and not credential_present(credentials, env):
        raise CallRefusedError(f"missing credential(s) in the environment: {list(credentials)}")


def urllib_transport(
    url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
) -> tuple[int, Any]:
    """POST JSON with the standard library (no extra dependency)."""
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except (ValueError, OSError):
            payload = {}
        return int(exc.code), payload


def timed(fn: Callable[[], tuple[int, Any]]) -> tuple[int, Any, float]:
    start = time.perf_counter()
    status, payload = fn()
    return status, payload, time.perf_counter() - start


class Recorder:
    """Record / replay: one JSON line per case id. A recorded case is never called again."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.done: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.done[str(rec["key"])] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        return self.done.get(key)

    def put(self, key: str, record: dict[str, Any]) -> None:
        rec = {"key": key, **record}
        self.done[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
