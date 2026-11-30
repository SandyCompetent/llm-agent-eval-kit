"""Call an agent deployed behind an HTTP endpoint."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from llm_agent_eval_kit.redact import redact, register_secret
from llm_agent_eval_kit.schema import HttpTargetConfig
from llm_agent_eval_kit.targets.base import TargetResult, to_text

_PLACEHOLDER = "{{input}}"
_SENSITIVE_HEADER_HINTS = ("auth", "key", "token", "secret", "cookie", "session", "password")


def render_body(template: Any, value: str | dict[str, Any]) -> Any:
    """Replace ``{{input}}`` placeholders in a JSON body template.

    A string that is exactly ``{{input}}`` becomes the raw input (so dict inputs
    stay objects). Placeholders inside longer strings are replaced with text.
    """
    if isinstance(template, str):
        if template == _PLACEHOLDER:
            return value
        if _PLACEHOLDER in template:
            return template.replace(_PLACEHOLDER, to_text(value))
        return template
    if isinstance(template, dict):
        return {k: render_body(v, value) for k, v in template.items()}
    if isinstance(template, list):
        return [render_body(v, value) for v in template]
    return template


def extract_path(data: Any, path: str) -> Any:
    """Follow a dotted path such as ``choices.0.message.content``."""
    current = data
    for part in path.split("."):
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                raise KeyError(f"output_path {path!r}: no list index {part!r}") from None
        elif isinstance(current, dict):
            if part not in current:
                raise KeyError(f"output_path {path!r}: key {part!r} not found in response")
            current = current[part]
        else:
            raise KeyError(f"output_path {path!r}: cannot index into {type(current).__name__}")
    return current


def safe_url(url: str) -> str:
    """Drop the query string and credentials so they never reach logs."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


class HttpTarget:
    def __init__(
        self,
        config: HttpTargetConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        headers = {name: secret.get_secret_value() for name, secret in config.headers.items()}
        for name, value in headers.items():
            if any(hint in name.lower() for hint in _SENSITIVE_HEADER_HINTS):
                register_secret(value)
                # Also mask the token part of "Bearer <token>" style values.
                register_secret(value.split(" ", 1)[-1])
        self._display_url = safe_url(config.url)
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=config.timeout_s,
            transport=transport,
            follow_redirects=False,
        )

    @property
    def overall_timeout_s(self) -> float:
        cfg = self.config
        backoff = float(sum(cfg.retry_backoff_s * 2**i for i in range(cfg.retries)))
        return cfg.timeout_s * (cfg.retries + 1) + backoff + 1.0

    async def invoke(self, value: str | dict[str, Any]) -> TargetResult:
        cfg = self.config
        body = render_body(cfg.body, value)
        start = time.perf_counter()
        error = "no attempt made"
        for attempt in range(cfg.retries + 1):
            retryable = True
            try:
                response = await self._client.request(cfg.method, cfg.url, json=body)
            except httpx.TimeoutException:
                error = f"timed out after {cfg.timeout_s:g}s calling {self._display_url}"
            except httpx.TransportError as exc:
                error = f"connection error calling {self._display_url}: {type(exc).__name__}"
            else:
                if response.status_code < 400:
                    return self._parse(response, start)
                snippet = redact(response.text[:200])
                error = f"HTTP {response.status_code} from {cfg.method} {self._display_url}"
                if snippet:
                    error += f": {snippet}"
                retryable = response.status_code >= 500 or response.status_code == 429
            if not retryable or attempt == cfg.retries:
                break
            await asyncio.sleep(cfg.retry_backoff_s * 2**attempt)
        return TargetResult(output=None, latency_ms=_elapsed_ms(start), error=redact(error))

    def _parse(self, response: httpx.Response, start: float) -> TargetResult:
        latency = _elapsed_ms(start)
        if self.config.output_path is None:
            return TargetResult(output=response.text, latency_ms=latency, raw=response.text)
        try:
            data = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return TargetResult(
                output=None,
                latency_ms=latency,
                error=f"response from {self._display_url} was not valid JSON",
            )
        try:
            extracted = extract_path(data, self.config.output_path)
        except KeyError as exc:
            return TargetResult(output=None, latency_ms=latency, error=str(exc.args[0]))
        return TargetResult(output=to_text(extracted), latency_ms=latency, raw=data)

    async def aclose(self) -> None:
        await self._client.aclose()


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
