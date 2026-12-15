"""A local Ollama model (``POST {host}/api/chat``), for development baselines on the PC: free,
private, no credential. Only a loopback host is accepted, so nothing leaves the machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from mabhas19.interpret import prompt as P
from mabhas19.interpret import schema as S
from mabhas19.interpret.providers import (
    CallRefusedError,
    ProviderResult,
    Transport,
    timed,
    urllib_transport,
)

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class Settings:
    model: str
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    timeout_s: float = 120.0


class OllamaExtractor:
    def __init__(
        self, settings: Settings, *, allow_local: bool = False, transport: Transport | None = None
    ) -> None:
        if not allow_local:
            raise CallRefusedError("local model calls need --allow-local")
        if urlparse(settings.host).hostname not in LOCAL_HOSTS:
            raise CallRefusedError(f"not a local host: {settings.host!r}")
        self.settings = settings
        self._post = transport or urllib_transport

    def body(
        self, message: str, previous: dict[str, str] | None = None, context: str | None = None
    ) -> dict[str, Any]:
        return {
            "model": self.settings.model,
            "messages": P.messages(message, previous, context=context),
            "format": S.JSON_SCHEMA,
            "stream": False,
            "options": {"temperature": self.settings.temperature},
        }

    def extract(
        self, message: str, previous: dict[str, str] | None = None, context: str | None = None
    ) -> ProviderResult:
        url = f"{self.settings.host.rstrip('/')}/api/chat"
        body = self.body(message, previous, context)
        status, payload, latency = timed(lambda: self._post(url, {}, body, self.settings.timeout_s))
        if status != 200 or not isinstance(payload, dict):
            return ProviderResult(None, latency, status, error=f"HTTP {status}")
        content = (payload.get("message") or {}).get("content")
        usage = {
            "prompt_tokens": payload.get("prompt_eval_count"),
            "completion_tokens": payload.get("eval_count"),
        }
        if not isinstance(content, str):
            return ProviderResult(None, latency, status, usage, "no response text")
        return ProviderResult(content, latency, status, usage)
