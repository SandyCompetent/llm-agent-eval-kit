from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from llm_agent_eval_kit.baseline import Baseline, compare
from llm_agent_eval_kit.results import CaseResult, JudgeSummary, RunResult, RunSummary
from llm_agent_eval_kit.runner import ExitCode, compute_exit_code


def make_result(
    scores: dict[str, tuple[str, float]], *, suite_hash: str = "h1", judge_hash: str = "j1"
) -> RunResult:
    now = datetime.now(timezone.utc)
    cases = [
        CaseResult(id=case_id, status=status, score=score, input="x")  # type: ignore[arg-type]
        for case_id, (status, score) in scores.items()
    ]
    total = len(cases)
    return RunResult(
        tool_version="0.1.0",
        suite="s",
        suite_hash=suite_hash,
        judge=JudgeSummary(model="m", prompt_version="v", config_hash=judge_hash),
        started_at=now,
        finished_at=now,
        duration_s=0,
        cases=cases,
        summary=RunSummary(
            total=total,
            passed=sum(c.status == "passed" for c in cases),
            failed=sum(c.status == "failed" for c in cases),
            errors=sum(c.status == "error" for c in cases),
            pass_rate=0,
            mean_score=sum(c.score for c in cases) / total,
        ),
    )


GOOD = {"refund-window": ("passed", 0.9), "delivery": ("passed", 1.0), "known-bad": ("failed", 0.2)}


def test_no_change_is_not_a_regression() -> None:
    comparison = compare(make_result(GOOD), Baseline.from_result(make_result(GOOD)))
    assert not comparison.regressed
    assert comparison.mean_delta == 0
    assert comparison.warnings == []


def test_newly_failing_case() -> None:
    current = make_result({**GOOD, "refund-window": ("failed", 0.4)})
    comparison = compare(current, Baseline.from_result(make_result(GOOD)))
    assert comparison.regressed
    (delta,) = comparison.newly_failing
    assert delta.describe() == "refund-window: 0.90 → 0.40 (passed -> failed)"


def test_score_drop_within_and_beyond_tolerance() -> None:
    base = Baseline.from_result(make_result(GOOD))
    # One judge point (0.25) on a single case is tolerated by default...
    one_point = compare(make_result({**GOOD, "delivery": ("passed", 0.75)}), base)
    assert one_point.score_drops == []
    # ...but the 0.083 mean drop still exceeds the 0.05 mean tolerance.
    assert one_point.aggregate_regression
    relaxed = compare(make_result({**GOOD, "delivery": ("passed", 0.75)}), base, max_regression=0.1)
    assert not relaxed.regressed
    big = compare(make_result({**GOOD, "delivery": ("passed", 0.5)}), base, max_regression=0.5)
    assert [d.id for d in big.score_drops] == ["delivery"]
    assert big.regressed
    strict = compare(make_result({**GOOD, "delivery": ("passed", 0.9)}), base, max_case_drop=0.05)
    assert [d.id for d in strict.score_drops] == ["delivery"]


def test_improvement_and_added_removed_cases() -> None:
    current = make_result(
        {
            "refund-window": ("passed", 0.9),
            "known-bad": ("passed", 1.0),
            "new-case": ("passed", 1.0),
        }
    )
    comparison = compare(current, Baseline.from_result(make_result(GOOD)))
    assert [d.id for d in comparison.newly_passing] == ["known-bad"]
    assert comparison.added == ["new-case"]
    assert comparison.removed == ["delivery"]
    assert not comparison.regressed


def test_aggregate_regression_from_many_small_drops() -> None:
    base = {f"c{i}": ("passed", 1.0) for i in range(5)}
    current = {f"c{i}": ("passed", 0.94) for i in range(5)}
    comparison = compare(
        make_result(current), Baseline.from_result(make_result(base)), max_regression=0.05
    )
    assert comparison.score_drops == []
    assert comparison.aggregate_regression
    assert comparison.regressed


def test_config_hash_warnings() -> None:
    base = Baseline.from_result(make_result(GOOD))
    comparison = compare(make_result(GOOD, suite_hash="h2", judge_hash="j2"), base)
    assert any("suite changed" in w for w in comparison.warnings)
    assert any("judge settings changed" in w for w in comparison.warnings)


def test_save_and_load_round_trip_and_results_json(tmp_path: Path) -> None:
    result = make_result(GOOD)
    saved = Baseline.from_result(result).save(tmp_path / "baseline.json")
    assert Baseline.load(saved).cases["refund-window"].score == 0.9
    # A full results.json also works as a baseline.
    result.save(tmp_path / "results.json")
    assert set(Baseline.load(tmp_path / "results.json").cases) == set(GOOD)


def test_exit_codes_with_fail_on() -> None:
    base = Baseline.from_result(make_result(GOOD))
    unchanged = make_result(GOOD)
    unchanged.comparison = compare(unchanged, base)
    # known-bad still fails: "both" and "failures" exit 1, "regressions" tolerates it.
    assert compute_exit_code(unchanged, "both") is ExitCode.FAILED
    assert compute_exit_code(unchanged, "failures") is ExitCode.FAILED
    assert compute_exit_code(unchanged, "regressions") is ExitCode.OK

    regressed = make_result({**GOOD, "delivery": ("failed", 0.0)})
    regressed.comparison = compare(regressed, base)
    assert compute_exit_code(regressed, "regressions") is ExitCode.FAILED
