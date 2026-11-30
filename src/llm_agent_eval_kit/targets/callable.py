"""Run a Python function as the agent under test."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llm_agent_eval_kit.errors import ConfigError
from llm_agent_eval_kit.loader import ensure_import_paths
from llm_agent_eval_kit.redact import redact
from llm_agent_eval_kit.schema import CallableTargetConfig
from llm_agent_eval_kit.targets.base import TargetResult, to_text


def resolve_ref(ref: str, search_paths: Sequence[Path] = ()) -> Callable[..., Any]:
    """Import ``module.path:attr.path`` and return the callable it names."""
    module_name, _, attr_path = ref.partition(":")
    if not module_name or not attr_path:
        raise ConfigError(f"target ref {ref!r} must look like 'package.module:function'")
    ensure_import_paths(list(search_paths))
    try:
        obj: Any = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(
            f"cannot import module {module_name!r} for target {ref!r}: {exc}"
        ) from exc
    for part in attr_path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ConfigError(f"{module_name!r} has no attribute {attr_path!r}") from None
    if not callable(obj):
        raise ConfigError(f"target {ref!r} is not callable")
    return obj  # type: ignore[no-any-return]


class CallableTarget:
    """Calls ``fn(input)``. Sync functions run in a worker thread so cases overlap."""

    def __init__(
        self,
        config: CallableTargetConfig,
        *,
        base_dir: Path | None = None,
        fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        search = [Path.cwd(), *([base_dir] if base_dir else [])]
        self.fn = fn if fn is not None else resolve_ref(config.ref, search)

    @property
    def overall_timeout_s(self) -> float:
        return self.config.timeout_s

    async def invoke(self, value: str | dict[str, Any]) -> TargetResult:
        start = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(self.fn):
                result = await self.fn(value)
            else:
                result = await asyncio.to_thread(self.fn, value)
                if inspect.isawaitable(result):  # e.g. an object with an async __call__
                    result = await result
        except Exception as exc:  # the agent's failure becomes a case error
            return TargetResult(
                output=None,
                latency_ms=_elapsed_ms(start),
                error=redact(f"{type(exc).__name__}: {exc}"),
            )
        return TargetResult(output=to_text(result), latency_ms=_elapsed_ms(start), raw=result)

    async def aclose(self) -> None:
        return None


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
