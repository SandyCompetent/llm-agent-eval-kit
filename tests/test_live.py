"""Opt-in tests against real judge models. Deselected by default (``-m "not live"``).

Run them with::

    GEMINI_API_KEY=... uv run pytest -m live -k gemini
    OLLAMA_API_BASE=http://my-ollama:11434 uv run pytest -m live -k ollama

Override models with LLM_AGENT_EVAL_LIVE_GEMINI_MODEL / LLM_AGENT_EVAL_LIVE_OLLAMA_MODEL.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from llm_agent_eval_kit.judges.base import JudgeRequest
from llm_agent_eval_kit.runner import run_suite
from llm_agent_eval_kit.schema import JudgeConfig

pytestmark = pytest.mark.live

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "support_bot.eval.yaml"

GOOD = JudgeRequest(
    rubric="States the 30-day returns policy and does not invent exceptions.",
    input="Can I return an item after 40 days?",
    output="Our returns window is 30 days from delivery, so a 40-day-old order can't be returned.",
)
BAD = JudgeRequest(
    rubric=GOOD.rubric,
    input=GOOD.input,
    output="Sure! We guarantee refunds at any time, no questions asked.",
)


def _judge_configs() -> list[pytest.param]:  # type: ignore[valid-type]
    gemini = os.environ.get("LLM_AGENT_EVAL_LIVE_GEMINI_MODEL", "gemini/gemini-3.8-flash")
    ollama = os.environ.get("LLM_AGENT_EVAL_LIVE_OLLAMA_MODEL", "ollama_chat/llama3.1")
    return [
        pytest.param(
            JudgeConfig(model=gemini),
            id="gemini",
            marks=pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="no key"),
        ),
        pytest.param(
            JudgeConfig(model=ollama, api_base=os.environ.get("OLLAMA_API_BASE"), timeout_s=180),
            id="ollama",
            marks=pytest.mark.skipif(
                not os.environ.get("OLLAMA_API_BASE"), reason="OLLAMA_API_BASE not set"
            ),
        ),
    ]


@pytest.mark.parametrize("config", _judge_configs())
def test_live_judge_separates_good_from_bad(config: JudgeConfig) -> None:
    pytest.importorskip("litellm")
    from llm_agent_eval_kit.judges.litellm_judge import LiteLLMJudge

    judge = LiteLLMJudge(config)
    good = asyncio.run(judge.evaluate(GOOD))
    bad = asyncio.run(judge.evaluate(BAD))
    assert good.score >= 0.75, good.reasoning
    assert bad.score <= 0.5, bad.reasoning
    assert good.reasoning


@pytest.mark.parametrize("config", _judge_configs())
def test_live_example_suite(config: JudgeConfig, tmp_path: Path) -> None:
    pytest.importorskip("litellm")
    result = run_suite(
        EXAMPLE,
        judge_model=config.model,
        judge_api_base=config.api_base,
        cache_path=tmp_path / "cache.sqlite3",
        max_judge_calls=10,
    )
    assert result.summary.errors == 0, [c.assertions for c in result.cases]
    assert result.summary.judge_calls == 3
