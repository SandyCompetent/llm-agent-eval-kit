"""Judges grade ``llm_rubric`` assertions."""

from __future__ import annotations

from llm_agent_eval_kit.judges.base import (
    PROMPT_VERSION,
    Judge,
    JudgeRequest,
    JudgeVerdict,
    build_messages,
    parse_verdict,
)
from llm_agent_eval_kit.judges.mock import MockJudge
from llm_agent_eval_kit.schema import JudgeConfig


def is_mock_model(model: str) -> bool:
    return model == "mock" or model.startswith("mock/")


def create_judge(config: JudgeConfig, *, offline: bool = False) -> Judge:
    """Pick the implementation from the model string.

    ``offline=True`` (replay-only cache mode) skips the API key check, because
    every verdict must come from the cache.
    """
    if is_mock_model(config.model):
        return MockJudge(config.model)
    from llm_agent_eval_kit.judges.litellm_judge import LiteLLMJudge

    return LiteLLMJudge(config, require_credentials=not offline)


__all__ = [
    "PROMPT_VERSION",
    "Judge",
    "JudgeRequest",
    "JudgeVerdict",
    "MockJudge",
    "build_messages",
    "create_judge",
    "is_mock_model",
    "parse_verdict",
]
