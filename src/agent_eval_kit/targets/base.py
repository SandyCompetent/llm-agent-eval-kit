"""Common types for the agent-under-test adapters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class TargetResult:
    """What the agent returned for one input.

    ``error`` is set instead of raising, so one broken case never stops a run.
    """

    output: str | None
    latency_ms: float
    error: str | None = None
    raw: Any = None


@runtime_checkable
class Target(Protocol):
    @property
    def overall_timeout_s(self) -> float:
        """Upper bound for one :meth:`invoke`, including retries."""
        ...

    async def invoke(self, value: str | dict[str, Any]) -> TargetResult: ...

    async def aclose(self) -> None: ...


def to_text(value: Any) -> str:
    """Normalise whatever the agent returned into the text that assertions see."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
