"""Save a known-good run as a baseline and compare later runs against it."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from llm_agent_eval_kit import __version__
from llm_agent_eval_kit.results import BaselineComparison, CaseDelta, RunResult

BASELINE_SCHEMA_VERSION = 1
_EPSILON = 1e-9


class BaselineCase(BaseModel):
    status: str
    score: float


class Baseline(BaseModel):
    schema_version: int = BASELINE_SCHEMA_VERSION
    tool_version: str = __version__
    suite: str
    suite_hash: str
    judge_hash: str | None = None
    judge_model: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    mean_score: float
    cases: dict[str, BaselineCase]

    @classmethod
    def from_result(cls, result: RunResult) -> Baseline:
        return cls(
            suite=result.suite,
            suite_hash=result.suite_hash,
            judge_hash=result.judge.config_hash if result.judge else None,
            judge_model=result.judge.model if result.judge else None,
            mean_score=result.summary.mean_score,
            cases={
                c.id: BaselineCase(status=c.status, score=round(c.score, 4)) for c in result.cases
            },
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        """Load a baseline file, or build one from a full ``results.json``."""
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if "summary" in data and isinstance(data.get("cases"), list):
            return cls.from_result(RunResult.model_validate(data))
        return cls.model_validate(data)


DEFAULT_MAX_REGRESSION = 0.05
# One rubric point on the judge's 1-5 scale. Single judged cases often move by one
# point between runs, so the per-case gate is looser than the mean gate.
DEFAULT_MAX_CASE_DROP = 0.25


def compare(
    result: RunResult,
    baseline: Baseline,
    *,
    max_regression: float = DEFAULT_MAX_REGRESSION,
    max_case_drop: float = DEFAULT_MAX_CASE_DROP,
    baseline_path: str | None = None,
) -> BaselineComparison:
    """Compare per-case and mean scores.

    A run regresses when a case that passed now fails, a single case score drops by
    more than ``max_case_drop``, or the mean score over shared cases drops by more
    than ``max_regression``.
    """
    current = {c.id: c for c in result.cases}
    shared = [case_id for case_id in current if case_id in baseline.cases]

    newly_failing: list[CaseDelta] = []
    newly_passing: list[CaseDelta] = []
    score_drops: list[CaseDelta] = []
    for case_id in shared:
        before, now = baseline.cases[case_id], current[case_id]
        delta = CaseDelta(
            id=case_id,
            baseline_score=before.score,
            current_score=round(now.score, 4),
            delta=round(now.score - before.score, 4),
            baseline_status=before.status,
            current_status=now.status,
        )
        was_passing, is_passing = before.status == "passed", now.status == "passed"
        if was_passing and not is_passing:
            newly_failing.append(delta)
        elif is_passing and not was_passing:
            newly_passing.append(delta)
        elif delta.delta < -max_case_drop - _EPSILON:
            score_drops.append(delta)

    mean_before = _mean(baseline.cases[i].score for i in shared)
    mean_now = _mean(current[i].score for i in shared)
    warnings: list[str] = []
    if baseline.suite_hash != result.suite_hash:
        warnings.append(
            "suite changed since the baseline was saved (cases or target edited); "
            "only matching case ids are compared"
        )
    current_judge_hash = result.judge.config_hash if result.judge else None
    if baseline.judge_hash and current_judge_hash and baseline.judge_hash != current_judge_hash:
        warnings.append(
            f"judge settings changed since the baseline ({baseline.judge_model} -> "
            f"{result.judge.model if result.judge else None}); score changes may come from the "
            "judge, not the agent"
        )
    if not shared:
        warnings.append("no case ids in common with the baseline")

    return BaselineComparison(
        baseline_path=baseline_path,
        max_regression=max_regression,
        max_case_drop=max_case_drop,
        newly_failing=newly_failing,
        newly_passing=newly_passing,
        score_drops=score_drops,
        added=sorted(set(current) - set(baseline.cases)),
        removed=sorted(set(baseline.cases) - set(current)),
        mean_score_baseline=round(mean_before, 4),
        mean_score_current=round(mean_now, 4),
        mean_delta=round(mean_now - mean_before, 4),
        aggregate_regression=bool(shared) and mean_now < mean_before - max_regression - _EPSILON,
        warnings=warnings,
    )


def _mean(values: Any) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
