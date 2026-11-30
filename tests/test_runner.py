from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from llm_agent_eval_kit.errors import ConfigError
from llm_agent_eval_kit.judges.base import JudgeRequest, JudgeVerdict, normalise
from llm_agent_eval_kit.loader import load_suite
from llm_agent_eval_kit.runner import (
    ExitCode,
    RunOptions,
    SuiteRunner,
    compute_exit_code,
    run_suite,
)
from llm_agent_eval_kit.targets.base import TargetResult

SUITE = """
suite: runner-demo
target: {{type: callable, ref: "fake_agent:{fn}", timeout_s: {timeout}}}
judge: {{model: openai/counting}}
concurrency: {concurrency}
cases:
  - id: a
    input: alpha
    tags: [x]
    assertions:
      - {{type: contains, value: alpha}}
      - {{type: llm_rubric, rubric: is good}}
  - id: b
    input: beta
    tags: [y]
    assertions:
      - {{type: contains, value: MISSING}}
      - {{type: llm_rubric, rubric: is good}}
  - id: c
    input: gamma
    assertions:
      - {{type: llm_rubric, rubric: is good, threshold: 0.9}}
"""


class CountingJudge:
    """Scores 4/5 (0.75) and records calls; cacheable so cache paths are exercised."""

    cacheable = True
    prompt_version = "test-v1"

    def __init__(self, raw: float = 4, delay: float = 0.0, fail: bool = False) -> None:
        self.model = "openai/counting"
        self.raw = raw
        self.delay = delay
        self.fail = fail
        self.calls: list[JudgeRequest] = []
        self.warnings: list[str] = []

    def identity(self) -> dict[str, Any]:
        return {"model": self.model, "prompt_version": self.prompt_version, "raw": self.raw}

    async def evaluate(self, request: JudgeRequest) -> JudgeVerdict:
        self.calls.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("provider down")
        return JudgeVerdict(
            score=normalise(self.raw),
            raw_score=self.raw,
            reasoning="fine",
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_tokens=10,
            completion_tokens=3,
            cost_usd=0.002,
        )


@pytest.fixture
def suite_path(write_suite: Callable[..., Path], agent_module: str) -> Callable[..., Path]:
    def _make(fn: str = "echo", timeout: float = 5, concurrency: int = 4) -> Path:
        return write_suite(SUITE.format(fn=fn, timeout=timeout, concurrency=concurrency))

    return _make


def options(tmp_path: Path, **kwargs: Any) -> RunOptions:
    return RunOptions(cache_path=tmp_path / "cache.sqlite3", **kwargs)


def test_end_to_end_statuses_scores_and_short_circuit(
    suite_path: Callable[..., Path], tmp_path: Path
) -> None:
    judge = CountingJudge()
    result = run_suite(suite_path(), options(tmp_path), judge=judge)

    a, b, c = result.cases
    assert (a.status, a.score) == ("passed", 0.875)  # mean of 1.0 and 0.75
    assert a.output == "echo: alpha"
    assert b.status == "failed"
    assert b.assertions[1].status == "skipped"  # judge not called after a deterministic fail
    assert c.status == "failed"  # 0.75 < 0.9 threshold
    assert "judge 0.75 < 0.90" in c.assertions[0].reason
    assert len(judge.calls) == 2

    s = result.summary
    assert (s.total, s.passed, s.failed, s.errors) == (3, 1, 2, 0)
    assert (s.judge_calls, s.judge_cache_hits) == (2, 0)
    assert (s.prompt_tokens, s.completion_tokens, s.est_cost_usd) == (20, 6, 0.004)
    assert result.judge is not None
    assert result.judge.model == "openai/counting"
    assert compute_exit_code(result) is ExitCode.FAILED


def test_judge_failed_cases_when_asked(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    judge = CountingJudge()
    run_suite(suite_path(), options(tmp_path, skip_judge_on_fail=False), judge=judge)
    assert len(judge.calls) == 3


def test_second_run_is_fully_cached(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    run_suite(suite_path(), options(tmp_path), judge=CountingJudge())
    judge = CountingJudge()
    result = run_suite(suite_path(), options(tmp_path), judge=judge)
    assert judge.calls == []
    assert (result.summary.judge_calls, result.summary.judge_cache_hits) == (0, 2)
    assert result.cases[0].assertions[1].details["cached"] is True
    assert "(cached)" in result.cases[0].assertions[1].reason


def test_replay_only_miss_is_an_error(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    judge = CountingJudge()
    result = run_suite(suite_path(), options(tmp_path, cache_mode="replay-only"), judge=judge)
    assert judge.calls == []
    assert result.cases[0].status == "error"
    assert "cache miss in replay-only mode" in result.cases[0].assertions[1].reason
    assert result.summary.unjudged_cases == ["a", "c"]
    assert not (tmp_path / "cache.sqlite3").exists()


def test_budget_stops_judging_and_lists_unjudged(
    suite_path: Callable[..., Path], tmp_path: Path
) -> None:
    judge = CountingJudge()
    result = run_suite(suite_path(concurrency=1), options(tmp_path, max_judge_calls=1), judge=judge)
    assert len(judge.calls) == 1
    s = result.summary
    assert s.budget_exhausted
    assert s.budget_reason == "max judge calls (1) reached"
    assert s.unjudged_cases == ["c"]
    assert result.case("c").status == "error"
    assert "budget exhausted" in result.case("c").assertions[0].reason
    # b already failed deterministically, so the run exits 1 rather than 2.
    assert compute_exit_code(result) is ExitCode.FAILED
    assert compute_exit_code(result, "regressions") is ExitCode.ERROR


def test_judge_exceptions_become_case_errors(
    suite_path: Callable[..., Path], tmp_path: Path
) -> None:
    result = run_suite(suite_path(), options(tmp_path), judge=CountingJudge(fail=True))
    assert result.case("c").status == "error"
    assert result.case("c").assertions[0].reason == "judge error: RuntimeError: provider down"


def test_target_errors_and_timeouts(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    result = run_suite(suite_path(fn="boom"), options(tmp_path), judge=CountingJudge())
    assert {c.status for c in result.cases} == {"error"}
    assert result.cases[0].error == "RuntimeError: agent exploded"
    assert all(a.status == "skipped" for a in result.cases[0].assertions)
    assert compute_exit_code(result) is ExitCode.ERROR

    result = run_suite(
        suite_path(fn="slow", timeout=0.05), options(tmp_path), judge=CountingJudge()
    )
    assert result.cases[0].error == "timed out after 0.05s"


def test_concurrency_cap(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    class TrackingTarget:
        overall_timeout_s = 5.0

        def __init__(self) -> None:
            self.active = 0
            self.peak = 0

        async def invoke(self, value: Any) -> TargetResult:
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.02)
            self.active -= 1
            return TargetResult(output=str(value), latency_ms=20)

        async def aclose(self) -> None:
            return None

    for cap in (1, 2):
        target = TrackingTarget()
        run_suite(
            suite_path(concurrency=cap), options(tmp_path), judge=CountingJudge(), target=target
        )
        assert target.peak == cap


def test_filters(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    by_id = run_suite(suite_path(), options(tmp_path, case_ids=["[ab]"]), judge=CountingJudge())
    assert [c.id for c in by_id.cases] == ["a", "b"]
    by_tag = run_suite(suite_path(), options(tmp_path, tags=["y"]), judge=CountingJudge())
    assert [c.id for c in by_tag.cases] == ["b"]


def test_missing_judge_config(write_suite: Callable[..., Path], agent_module: str) -> None:
    path = write_suite(
        SUITE.format(fn="echo", timeout=5, concurrency=1).replace(
            "judge: {model: openai/counting}\n", ""
        )
    )
    with pytest.raises(ConfigError, match="use llm_rubric but no judge is configured"):
        SuiteRunner(load_suite(path))
    # --judge on the command line fills the gap.
    runner = SuiteRunner(load_suite(path), RunOptions(judge_model="mock", cache_mode="off"))
    assert runner.judge is not None
    assert runner.judge.model == "mock"


def test_judge_override_keeps_other_settings(suite_path: Callable[..., Path]) -> None:
    runner = SuiteRunner(
        load_suite(suite_path()),
        RunOptions(judge_model="mock/pass", judge_api_base="http://ollama:11434", cache_mode="off"),
    )
    assert runner.judge_config is not None
    assert runner.judge_config.model == "mock/pass"
    assert runner.judge_config.api_base == "http://ollama:11434"


def test_replay_only_needs_no_api_key(
    suite_path: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forked PRs have no secrets; replay-only must still start and report misses."""
    pytest.importorskip("litellm")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        SuiteRunner(load_suite(suite_path()), options(tmp_path, judge_model="openai/gpt-4o-mini"))
    result = run_suite(
        suite_path(), options(tmp_path, judge_model="openai/gpt-4o-mini", cache_mode="replay-only")
    )
    assert result.summary.unjudged_cases == ["a", "c"]


def test_mock_judge_is_never_cached(suite_path: Callable[..., Path], tmp_path: Path) -> None:
    runner = SuiteRunner(load_suite(suite_path()), options(tmp_path, judge_model="mock"))
    assert runner.cache is None


def test_buggy_custom_assertion_is_contained(
    write_suite: Callable[..., Path], agent_module: str, tmp_path: Path
) -> None:
    (tmp_path / "buggy_checks.py").write_text(
        "from typing import Literal\n"
        "from llm_agent_eval_kit import register_assertion\n"
        "from llm_agent_eval_kit.schema import AssertionConfig\n"
        "class Buggy(AssertionConfig):\n"
        "    type: Literal['buggy']\n"
        "@register_assertion('buggy', Buggy)\n"
        "def check(config, ctx):\n"
        "    raise ZeroDivisionError('oops')\n",
        encoding="utf-8",
    )
    path = write_suite(
        """
        suite: d
        plugins: [buggy_checks]
        target: {type: callable, ref: "fake_agent:echo"}
        cases:
          - {id: a, input: x, assertions: [{type: buggy}]}
        """
    )
    result = run_suite(path, cache_mode="off")
    assert result.cases[0].status == "error"
    assert result.cases[0].assertions[0].reason == "assertion raised ZeroDivisionError: oops"


def test_suite_hash_ignores_headers_and_judge(write_suite: Callable[..., Path]) -> None:
    from llm_agent_eval_kit.runner import suite_hash

    base = """
    suite: h
    target: {type: http, url: "https://x.example", headers: {Authorization: "Bearer %s"}}
    judge: {model: %s}
    cases: [{id: a, input: x, assertions: [{type: json_valid}]}]
    """
    one = load_suite(write_suite(base % ("aaaaaaaaaa", "mock"), "one.yaml")).suite
    two = load_suite(write_suite(base % ("bbbbbbbbbb", "mock/pass"), "two.yaml")).suite
    assert suite_hash(one) == suite_hash(two)
