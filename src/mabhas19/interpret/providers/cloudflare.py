"""Cloudflare Workers AI over REST (``POST /client/v4/accounts/{account}/ai/run/{model}``).

Credentials from the environment only: ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_API_TOKEN``
(a token limited to Workers AI). They are never printed, logged or recorded. The Free plan
returns an error past its daily allowance (10,000 neurons, reset 00:00 UTC) instead of billing;
such an error stops the run (:class:`QuotaError`). The operator confirms the Free plan per run.

``json_mode``: send the extraction schema as ``response_format`` (``json_schema``). Cloudflare
lists JSON mode for some models only; without it the schema goes in the prompt. Either way the
output is parsed and validated locally - the provider's JSON is never trusted.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mabhas19.interpret import prompt as P
from mabhas19.interpret import schema as S
from mabhas19.interpret.providers import (
    CallRefusedError,
    Ledger,
    ProviderResult,
    QuotaError,
    Transport,
    authorize,
    timed,
    urllib_transport,
)

API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
MODELS_API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/models/search"
CREDENTIALS = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")
# Workers AI models available on the Free plan (account model list, read 2026-12-15); models that
# need Workers Paid (kimi-k2.x, glm-5.2) are deliberately absent
APPROVED = (
    "@cf/google/gemma-4-26b-a4b-it",
    "@cf/openai/gpt-oss-120b",
    "@cf/openai/gpt-oss-20b",
    "@cf/zai-org/glm-4.7-flash",
    "@cf/qwen/qwen3.8-27b",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
)
_QUOTA_HINTS = ("neuron", "quota", "limit", "exceeded", "capacity")
# neurons per million (input, output) tokens: developers.cloudflare.com/workers-ai/platform/pricing
# (page dated 2026-11-18, read 2026-12-15). A model without a published rate cannot be metered and
# is never called.
NEURON_RATES: dict[str, tuple[float, float]] = {
    "@cf/google/gemma-4-26b-a4b-it": (9091, 27273),
    "@cf/openai/gpt-oss-120b": (31818, 68182),
    "@cf/openai/gpt-oss-20b": (18182, 27273),
    "@cf/zai-org/glm-4.7-flash": (5500, 36400),
    "@cf/qwen/qwen3.8-27b": (40909, 290909),
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast": (26668, 204805),
}
# a call whose usage is missing is charged as if this large (fail closed on the budget)
UNMETERED_TOKENS = (8000, 1000)


def neurons(model: str, usage: Mapping[str, Any]) -> float:
    """The neurons a call used: the provider's own figure (``usage.neurons``) when it reports
    one, else from the token usage and the model's published rate."""
    metered = usage.get("neurons")
    if isinstance(metered, (int, float)) and not isinstance(metered, bool) and metered >= 0:
        return float(metered)
    rate_in, rate_out = NEURON_RATES[model]
    t_in, t_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not isinstance(t_in, (int, float)) or not isinstance(t_out, (int, float)):
        t_in, t_out = UNMETERED_TOKENS
    return (t_in * rate_in + t_out * rate_out) / 1_000_000


@dataclass(frozen=True)
class Settings:
    model: str
    json_mode: bool = True
    max_tokens: int = 600
    temperature: float = 0.0
    timeout_s: float = 20.0
    # extraction needs no reasoning: on reasoning models it spends the output budget before the
    # JSON (smoke check 2026-12-15: gemma-4 used all 600 tokens in ``reasoning``, no content)
    thinking: bool = False


class CloudflareExtractor:
    def __init__(  # noqa: PLR0913
        self,
        settings: Settings,
        *,
        allow_external: bool = False,
        manifest_frozen: bool = False,
        free_plan_confirmed: bool = False,
        ledger: Ledger,
        env: Mapping[str, str] | None = None,
        transport: Transport | None = None,
    ) -> None:
        authorize(
            allow_external=allow_external,
            manifest_frozen=manifest_frozen,
            model=settings.model,
            approved=APPROVED,
            credentials=CREDENTIALS,
            env=env,
        )
        if settings.model not in NEURON_RATES:
            raise CallRefusedError(f"no published neuron rate for {settings.model!r}: not metered")
        if not free_plan_confirmed:
            raise CallRefusedError(
                "confirm the Cloudflare account is on the Workers Free plan (--free-plan-confirmed)"
            )
        self.settings = settings
        self.ledger = ledger
        self._env = os.environ if env is None else env
        self._post = transport or urllib_transport

    def body(
        self, message: str, previous: dict[str, str] | None = None, context: str | None = None
    ) -> dict[str, Any]:
        s = self.settings
        body: dict[str, Any] = {
            "messages": P.messages(
                message, previous, inline_schema=not s.json_mode, context=context
            ),
            "max_tokens": s.max_tokens,
            "temperature": s.temperature,
        }
        if not s.thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if s.json_mode:
            body["response_format"] = {"type": "json_schema", "json_schema": S.JSON_SCHEMA}
        return body

    def extract(
        self, message: str, previous: dict[str, str] | None = None, context: str | None = None
    ) -> ProviderResult:
        self.ledger.admit()
        url = API.format(account=self._env["CLOUDFLARE_ACCOUNT_ID"], model=self.settings.model)
        headers = {"Authorization": f"Bearer {self._env['CLOUDFLARE_API_TOKEN']}"}
        body = self.body(message, previous, context)
        try:
            status, payload, latency = timed(
                lambda: self._post(url, headers, body, self.settings.timeout_s)
            )
        except OSError as exc:  # timeout / network: a failed call (recorded, never retried); it
            # may still have been metered, so the budget books it as a large call
            self.ledger.add(neurons(self.settings.model, {}))
            return ProviderResult(
                None, self.settings.timeout_s, 0,
                {"neurons": round(neurons(self.settings.model, {}), 3), "neurons_estimated": True},
                f"transport: {type(exc).__name__}",
            )  # fmt: skip
        try:
            result = parse_response(status, payload, latency)
        except QuotaError:
            self.ledger.add()
            raise
        n = neurons(self.settings.model, result.usage) if status == 200 else 0.0
        estimated = "neurons" not in result.usage
        result.usage = {**result.usage, "neurons": round(n, 3), "neurons_estimated": estimated}
        self.ledger.add(n)
        return result


def _errors(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    errs = payload.get("errors") or []
    return "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errs)


def parse_response(status: int, payload: Any, latency: float) -> ProviderResult:
    """The model output of a Workers AI response (``result.response``: text, or an object in
    JSON mode; or an OpenAI-style ``choices`` list). A quota error raises :class:`QuotaError`."""
    errors = _errors(payload)
    if status == 429 or (status >= 400 and any(h in errors.lower() for h in _QUOTA_HINTS)):
        raise QuotaError(f"HTTP {status}: {errors or 'allowance used up'}")
    if status != 200 or not isinstance(payload, dict) or payload.get("success") is False:
        return ProviderResult(None, latency, status, error=errors or f"HTTP {status}")
    result = payload.get("result") or {}
    usage = dict(result.get("usage") or {}) if isinstance(result, dict) else {}
    raw: Any = None
    if isinstance(result, dict):
        raw = result.get("response")
        if raw is None and result.get("choices"):
            raw = (result["choices"][0].get("message") or {}).get("content")
    if not isinstance(raw, (str, dict)):
        return ProviderResult(None, latency, status, usage, "no response text")
    return ProviderResult(raw, latency, status, usage)


def model_listed(model: str, env: Mapping[str, str] | None = None, timeout: float = 20.0) -> bool:
    """Read-only: the account's Workers AI model catalogue lists ``model`` (also proves the token
    authenticates). The token never leaves the request header."""
    import urllib.error  # noqa: PLC0415
    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    e = os.environ if env is None else env
    name = model.rsplit("/", 1)[-1]
    url = (
        MODELS_API.format(account=e["CLOUDFLARE_ACCOUNT_ID"])
        + "?"
        + urllib.parse.urlencode({"search": name})
    )
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {e['CLOUDFLARE_API_TOKEN']}"}, method="GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise CallRefusedError(
            f"model catalogue: HTTP {exc.code} (token or account rejected)"
        ) from None
    return any(m.get("name") == model for m in payload.get("result") or [])
