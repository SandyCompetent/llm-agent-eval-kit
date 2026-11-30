"""JSON-serialisable result models written to ``results.json``."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

OutcomeStatus = Literal["passed", "failed", "error", "skipped"]
CaseStatus = Literal["passed", "failed", "error"]

RESULTS_SCHEMA_VERSION = 1


def stable_hash(value: Any) -> str:
    """Short, order-independent SHA-256 of a JSON-compatible value."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AssertionOutcome(BaseModel):
    """Result of one assertion on one case.

    ``score`` is 0-1. Deterministic checks score 0 or 1; the judge scores in between.
    ``skipped`` outcomes (for example the judge after a deterministic failure) do not
    count towards the case score.
    """

    type: str
    status: OutcomeStatus
    score: float | None = None
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class CaseResult(BaseModel):
    id: str
    status: CaseStatus
    score: float
    input: str | dict[str, Any]
    expected: str | None = None
    output: str | None = None
    latency_ms: float | None = None
    error: str | None = None
    tags: list[str] = Field(default_factory=list)
    assertions: list[AssertionOutcome] = Field(default_factory=list)

    @property
    def first_problem(self) -> AssertionOutcome | None:
        """The first failed or errored assertion, if any."""
        for outcome in self.assertions:
            if outcome.status in ("failed", "error"):
                return outcome
        return None


class JudgeSummary(BaseModel):
    model: str
    prompt_version: str
    config_hash: str


class RunSummary(BaseModel):
    total: int
    passed: int
    failed: int
    errors: int
    pass_rate: float
    mean_score: float
    judge_calls: int = 0
    judge_cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Estimated from LiteLLM's pricing data. None when no live call reported a cost.
    est_cost_usd: float | None = None
    budget_exhausted: bool = False
    budget_reason: str | None = None
    unjudged_cases: list[str] = Field(default_factory=list)


class CaseDelta(BaseModel):
    id: str
    baseline_score: float
    current_score: float
    delta: float
    baseline_status: str
    current_status: str

    def describe(self) -> str:
        change = (
            f"{self.baseline_status} -> {self.current_status}"
            if self.baseline_status != self.current_status
            else self.current_status
        )
        return f"{self.id}: {self.baseline_score:.2f} → {self.current_score:.2f} ({change})"


class BaselineComparison(BaseModel):
    baseline_path: str | None = None
    max_regression: float
    max_case_drop: float
    newly_failing: list[CaseDelta] = Field(default_factory=list)
    newly_passing: list[CaseDelta] = Field(default_factory=list)
    score_drops: list[CaseDelta] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    mean_score_baseline: float
    mean_score_current: float
    mean_delta: float
    aggregate_regression: bool = False
    warnings: list[str] = Field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return bool(self.newly_failing or self.score_drops or self.aggregate_regression)


class RunResult(BaseModel):
    schema_version: int = RESULTS_SCHEMA_VERSION
    tool_version: str
    suite: str
    suite_path: str | None = None
    suite_hash: str
    judge: JudgeSummary | None = None
    started_at: datetime
    finished_at: datetime
    duration_s: float
    cases: list[CaseResult]
    summary: RunSummary
    comparison: BaselineComparison | None = None
    warnings: list[str] = Field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> RunResult:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def case(self, case_id: str) -> CaseResult:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)
