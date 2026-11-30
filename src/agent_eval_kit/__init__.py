"""agent-eval-kit: regression-test LLM agents with YAML cases and any-model judges.

Public API (imported lazily so the pytest plugin stays cheap to load)::

    from agent_eval_kit import run_suite, load_suite, register_assertion

    result = run_suite("evals/support.eval.yaml", judge_model="mock")
    assert result.summary.failed == 0
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, str] = {
    "AssertionContext": "agent_eval_kit.assertions.registry",
    "AssertionOutcome": "agent_eval_kit.results",
    "CacheMode": "agent_eval_kit.cache",
    "CaseResult": "agent_eval_kit.results",
    "Judge": "agent_eval_kit.judges.base",
    "JudgeConfig": "agent_eval_kit.schema",
    "JudgeRequest": "agent_eval_kit.judges.base",
    "JudgeVerdict": "agent_eval_kit.judges.base",
    "LoadedSuite": "agent_eval_kit.loader",
    "MockJudge": "agent_eval_kit.judges.mock",
    "RunOptions": "agent_eval_kit.runner",
    "RunResult": "agent_eval_kit.results",
    "Suite": "agent_eval_kit.schema",
    "load_suite": "agent_eval_kit.loader",
    "register_assertion": "agent_eval_kit.assertions.registry",
    "run_suite": "agent_eval_kit.runner",
    "run_suite_async": "agent_eval_kit.runner",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]

if TYPE_CHECKING:  # pragma: no cover - imports for type checkers only
    from agent_eval_kit.assertions.registry import AssertionContext, register_assertion
    from agent_eval_kit.cache import CacheMode
    from agent_eval_kit.judges.base import Judge, JudgeRequest, JudgeVerdict
    from agent_eval_kit.judges.mock import MockJudge
    from agent_eval_kit.loader import LoadedSuite, load_suite
    from agent_eval_kit.results import AssertionOutcome, CaseResult, RunResult
    from agent_eval_kit.runner import RunOptions, run_suite, run_suite_async
    from agent_eval_kit.schema import JudgeConfig, Suite


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'agent_eval_kit' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
