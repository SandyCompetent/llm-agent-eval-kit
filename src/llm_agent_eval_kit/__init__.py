"""llm-agent-eval-kit: regression-test LLM agents with YAML cases and any-model judges.

Public API (imported lazily so the pytest plugin stays cheap to load)::

    from llm_agent_eval_kit import run_suite, load_suite, register_assertion

    result = run_suite("evals/support.eval.yaml", judge_model="mock")
    assert result.summary.failed == 0
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, str] = {
    "AssertionContext": "llm_agent_eval_kit.assertions.registry",
    "AssertionOutcome": "llm_agent_eval_kit.results",
    "CacheMode": "llm_agent_eval_kit.cache",
    "CaseResult": "llm_agent_eval_kit.results",
    "Judge": "llm_agent_eval_kit.judges.base",
    "JudgeConfig": "llm_agent_eval_kit.schema",
    "JudgeRequest": "llm_agent_eval_kit.judges.base",
    "JudgeVerdict": "llm_agent_eval_kit.judges.base",
    "LoadedSuite": "llm_agent_eval_kit.loader",
    "MockJudge": "llm_agent_eval_kit.judges.mock",
    "RunOptions": "llm_agent_eval_kit.runner",
    "RunResult": "llm_agent_eval_kit.results",
    "Suite": "llm_agent_eval_kit.schema",
    "load_suite": "llm_agent_eval_kit.loader",
    "register_assertion": "llm_agent_eval_kit.assertions.registry",
    "run_suite": "llm_agent_eval_kit.runner",
    "run_suite_async": "llm_agent_eval_kit.runner",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]

if TYPE_CHECKING:  # pragma: no cover - imports for type checkers only
    from llm_agent_eval_kit.assertions.registry import AssertionContext, register_assertion
    from llm_agent_eval_kit.cache import CacheMode
    from llm_agent_eval_kit.judges.base import Judge, JudgeRequest, JudgeVerdict
    from llm_agent_eval_kit.judges.mock import MockJudge
    from llm_agent_eval_kit.loader import LoadedSuite, load_suite
    from llm_agent_eval_kit.results import AssertionOutcome, CaseResult, RunResult
    from llm_agent_eval_kit.runner import RunOptions, run_suite, run_suite_async
    from llm_agent_eval_kit.schema import JudgeConfig, Suite


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'llm_agent_eval_kit' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
