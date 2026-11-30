"""Run a suite: target -> deterministic assertions -> judge -> results.

Order inside each case keeps runs cheap: deterministic checks run first, and by
default the judge is skipped once one of them has already failed the case.
"""

from __future__ import annotations

import asyncio
import enum
import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from llm_agent_eval_kit import __version__
from llm_agent_eval_kit.assertions import AssertionContext, default_registry
from llm_agent_eval_kit.assertions.registry import normalise_check_result
from llm_agent_eval_kit.baseline import (
    DEFAULT_MAX_CASE_DROP,
    DEFAULT_MAX_REGRESSION,
    Baseline,
    compare,
)
from llm_agent_eval_kit.budget import BudgetGuard
from llm_agent_eval_kit.cache import DEFAULT_CACHE_PATH, CacheMode, JudgeCache, cache_key
from llm_agent_eval_kit.errors import ConfigError, JudgeError
from llm_agent_eval_kit.judges import Judge, JudgeRequest, JudgeVerdict, create_judge
from llm_agent_eval_kit.loader import LoadedSuite, load_suite
from llm_agent_eval_kit.redact import redact
from llm_agent_eval_kit.results import (
    AssertionOutcome,
    CaseResult,
    CaseStatus,
    JudgeSummary,
    RunResult,
    RunSummary,
    stable_hash,
)
from llm_agent_eval_kit.schema import AssertionConfig, Case, JudgeConfig, LlmRubricAssertion, Suite
from llm_agent_eval_kit.targets import Target, TargetResult, create_target

FailOn = Literal["failures", "regressions", "both"]


class ExitCode(enum.IntEnum):
    OK = 0
    FAILED = 1  # failing cases or a regression against the baseline
    ERROR = 2  # bad config, judge/cache problems, budget exhausted


@dataclass
class RunOptions:
    judge_model: str | None = None
    judge_api_base: str | None = None
    cache_mode: CacheMode | str = CacheMode.READ_WRITE
    cache_path: Path | str = DEFAULT_CACHE_PATH
    max_judge_calls: int | None = None
    max_cost_usd: float | None = None
    concurrency: int | None = None
    skip_judge_on_fail: bool = True
    #: fnmatch patterns matched against case ids; empty means all cases.
    case_ids: Sequence[str] = field(default_factory=tuple)
    #: only run cases that have at least one of these tags.
    tags: Sequence[str] = field(default_factory=tuple)


def effective_judge_config(suite: Suite, options: RunOptions) -> JudgeConfig | None:
    config = suite.judge
    if options.judge_model:
        base = config.model_dump() if config else {}
        base["model"] = options.judge_model
        config = JudgeConfig.model_validate(base)
    if options.judge_api_base and config is not None:
        config = config.model_copy(update={"api_base": options.judge_api_base})
    return config


def suite_hash(suite: Suite) -> str:
    data = suite.model_dump(mode="json", by_alias=True)
    for key in ("judge", "concurrency", "description", "plugins"):
        data.pop(key, None)
    data.get("target", {}).pop("headers", None)
    return stable_hash(data)


class SuiteRunner:
    """Owns the target, judge, cache and budget for one suite.

    The CLI calls :meth:`run_all`; the pytest plugin calls :meth:`run_case` per item.
    """

    def __init__(
        self,
        suite: Suite | LoadedSuite,
        options: RunOptions | None = None,
        *,
        judge: Judge | None = None,
        target: Target | None = None,
    ) -> None:
        loaded = suite if isinstance(suite, LoadedSuite) else LoadedSuite(suite=suite)
        self.loaded = loaded
        self.suite = loaded.suite
        self.options = options or RunOptions()
        self.cases = self._select_cases()

        needs_judge = any(case.uses_judge for case in self.cases)
        self.judge_config = effective_judge_config(self.suite, self.options)
        self.judge: Judge | None = judge
        if self.judge is None and needs_judge:
            if self.judge_config is None:
                users = [c.id for c in self.cases if c.uses_judge]
                raise ConfigError(
                    f"cases {', '.join(users[:5])} use llm_rubric but no judge is configured; "
                    "add a 'judge:' section to the suite or pass --judge MODEL"
                )
            replay_only = CacheMode(self.options.cache_mode) is CacheMode.REPLAY_ONLY
            self.judge = create_judge(self.judge_config, offline=replay_only)

        self.target: Target = target or create_target(self.suite.target, base_dir=loaded.base_dir)
        self.cache: JudgeCache | None = None
        if self.judge is not None and self.judge.cacheable:
            self.cache = JudgeCache(self.options.cache_path, CacheMode(self.options.cache_mode))
        self.budget = BudgetGuard(self.options.max_judge_calls, self.options.max_cost_usd)

        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._cost: float | None = None
        self.unjudged: list[str] = []

    # ------------------------------------------------------------------ selection

    def _select_cases(self) -> list[Case]:
        cases = list(self.suite.cases)
        patterns = list(self.options.case_ids)
        if patterns:
            cases = [c for c in cases if any(fnmatch.fnmatchcase(c.id, p) for p in patterns)]
        tags = set(self.options.tags)
        if tags:
            cases = [c for c in cases if tags.intersection(c.tags)]
        return cases

    @property
    def concurrency(self) -> int:
        return max(1, self.options.concurrency or self.suite.concurrency)

    # ------------------------------------------------------------------ running

    async def run_all(self) -> RunResult:
        started = datetime.now(timezone.utc)
        semaphore = asyncio.Semaphore(self.concurrency)

        async def guarded(case: Case) -> CaseResult:
            async with semaphore:
                return await self.run_case(case)

        results = list(await asyncio.gather(*(guarded(c) for c in self.cases)))
        return self.build_result(results, started, datetime.now(timezone.utc))

    async def run_case(self, case: Case) -> CaseResult:
        target_result = await self._invoke(case)
        if target_result.error is not None:
            return CaseResult(
                id=case.id,
                status="error",
                score=0.0,
                input=case.input,
                expected=case.expected,
                output=target_result.output,
                latency_ms=round(target_result.latency_ms, 1),
                error=target_result.error,
                tags=case.tags,
                assertions=[
                    AssertionOutcome(type=a.type, status="skipped", reason="target error")
                    for a in case.assertions
                ],
            )

        output = target_result.output or ""
        ctx = AssertionContext(
            output=output, latency_ms=target_result.latency_ms, input=case.input, case=case
        )
        outcomes: list[AssertionOutcome | None] = [None] * len(case.assertions)
        deterministic_failed = False
        for index, config in enumerate(case.assertions):
            spec = default_registry.get(config.type)
            if spec.uses_judge:
                continue
            outcome = self._check(spec.check, config, ctx)
            outcomes[index] = outcome
            deterministic_failed |= outcome.status == "failed"

        for index, config in enumerate(case.assertions):
            if outcomes[index] is not None:
                continue
            if deterministic_failed and self.options.skip_judge_on_fail:
                outcomes[index] = AssertionOutcome(
                    type=config.type,
                    status="skipped",
                    reason="not judged: a deterministic assertion already failed",
                )
            elif isinstance(config, LlmRubricAssertion):
                outcomes[index] = await self._judge(case, config, output)
            else:  # a custom assertion registered with uses_judge but unknown to the runner
                outcomes[index] = AssertionOutcome(
                    type=config.type, status="error", reason="no runner support for this type"
                )

        final = [o for o in outcomes if o is not None]
        return CaseResult(
            id=case.id,
            status=_case_status(final),
            score=_case_score(final),
            input=case.input,
            expected=case.expected,
            output=output,
            latency_ms=round(target_result.latency_ms, 1),
            tags=case.tags,
            assertions=final,
        )

    async def _invoke(self, case: Case) -> TargetResult:
        timeout = self.target.overall_timeout_s
        try:
            return await asyncio.wait_for(self.target.invoke(case.input), timeout=timeout)
        except asyncio.TimeoutError:
            return TargetResult(
                output=None, latency_ms=timeout * 1000, error=f"timed out after {timeout:g}s"
            )

    @staticmethod
    def _check(check: Any, config: AssertionConfig, ctx: AssertionContext) -> AssertionOutcome:
        try:
            return normalise_check_result(config, check(config, ctx))
        except Exception as exc:  # a buggy custom assertion must not kill the run
            return AssertionOutcome(
                type=config.type,
                status="error",
                reason=redact(f"assertion raised {type(exc).__name__}: {exc}"),
            )

    async def _judge(self, case: Case, config: LlmRubricAssertion, output: str) -> AssertionOutcome:
        assert self.judge is not None  # guaranteed by __init__ for judged cases
        request = JudgeRequest(
            rubric=config.rubric, input=case.input, output=output, expected=case.expected
        )
        verdict: JudgeVerdict | None = None
        key: str | None = None
        if self.cache is not None and self.cache.enabled:
            key = cache_key(self.judge.identity(), request)
            verdict = self.cache.get(key)
            if verdict is not None:
                self.cache_hits += 1
            elif self.cache.mode is CacheMode.REPLAY_ONLY:
                self._mark_unjudged(case.id)
                return AssertionOutcome(
                    type=config.type,
                    status="error",
                    reason="not judged: cache miss in replay-only mode (the agent output, "
                    "rubric or judge changed since the cache was recorded)",
                )

        if verdict is None:
            if not self.budget.try_acquire():
                self._mark_unjudged(case.id)
                return AssertionOutcome(
                    type=config.type,
                    status="error",
                    reason=f"not judged: budget exhausted, {self.budget.exhausted_reason}",
                )
            try:
                verdict = await self.judge.evaluate(request)
            except JudgeError as exc:
                return AssertionOutcome(
                    type=config.type, status="error", reason=redact(f"judge error: {exc}")
                )
            except Exception as exc:
                return AssertionOutcome(
                    type=config.type,
                    status="error",
                    reason=redact(f"judge error: {type(exc).__name__}: {exc}"),
                )
            self.prompt_tokens += verdict.prompt_tokens or 0
            self.completion_tokens += verdict.completion_tokens or 0
            if verdict.cost_usd is not None:
                self._cost = (self._cost or 0.0) + verdict.cost_usd
            self.budget.record_cost(verdict.cost_usd)
            if self.cache is not None and key is not None:
                self.cache.put(key, verdict)

        passed = verdict.score >= config.threshold - 1e-9
        cached = " (cached)" if verdict.cached else ""
        return AssertionOutcome(
            type=config.type,
            status="passed" if passed else "failed",
            score=round(verdict.score, 4),
            reason=(
                f"judge {verdict.score:.2f} {'>=' if passed else '<'} {config.threshold:.2f}"
                f"{cached}: {verdict.reasoning}"
            ),
            details={
                "model": verdict.model,
                "prompt_version": verdict.prompt_version,
                "raw_score": verdict.raw_score,
                "threshold": config.threshold,
                "reasoning": verdict.reasoning,
                "cached": verdict.cached,
                "prompt_tokens": verdict.prompt_tokens,
                "completion_tokens": verdict.completion_tokens,
                "cost_usd": verdict.cost_usd,
            },
        )

    def _mark_unjudged(self, case_id: str) -> None:
        if case_id not in self.unjudged:
            self.unjudged.append(case_id)

    # ------------------------------------------------------------------ results

    def build_result(
        self, cases: list[CaseResult], started: datetime, finished: datetime
    ) -> RunResult:
        total = len(cases)
        passed = sum(c.status == "passed" for c in cases)
        failed = sum(c.status == "failed" for c in cases)
        errors = sum(c.status == "error" for c in cases)
        judge_summary = None
        if self.judge is not None:
            judge_summary = JudgeSummary(
                model=self.judge.model,
                prompt_version=self.judge.prompt_version,
                config_hash=stable_hash(self.judge.identity()),
            )
        warnings = list(self.judge.warnings) if self.judge is not None else []
        return RunResult(
            tool_version=__version__,
            suite=self.suite.suite,
            suite_path=str(self.loaded.path) if self.loaded.path else None,
            suite_hash=suite_hash(self.suite),
            judge=judge_summary,
            started_at=started,
            finished_at=finished,
            duration_s=round((finished - started).total_seconds(), 3),
            cases=cases,
            summary=RunSummary(
                total=total,
                passed=passed,
                failed=failed,
                errors=errors,
                pass_rate=round(passed / total, 4) if total else 0.0,
                mean_score=round(sum(c.score for c in cases) / total, 4) if total else 0.0,
                judge_calls=self.budget.calls,
                judge_cache_hits=self.cache_hits,
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                est_cost_usd=round(self._cost, 6) if self._cost is not None else None,
                budget_exhausted=self.budget.exhausted,
                budget_reason=self.budget.exhausted_reason,
                unjudged_cases=list(self.unjudged),
            ),
            warnings=warnings,
        )

    async def aclose(self) -> None:
        await self.target.aclose()
        if self.cache is not None:
            self.cache.close()


def _case_status(outcomes: list[AssertionOutcome]) -> CaseStatus:
    if any(o.status == "failed" for o in outcomes):
        return "failed"
    if any(o.status == "error" for o in outcomes):
        return "error"
    return "passed"


def _case_score(outcomes: list[AssertionOutcome]) -> float:
    scores = [o.score for o in outcomes if o.status in ("passed", "failed") and o.score is not None]
    return round(sum(scores) / len(scores), 4) if scores else 0.0


# --------------------------------------------------------------------------- entry points


async def run_suite_async(
    suite: str | Path | Suite | LoadedSuite,
    options: RunOptions | None = None,
    *,
    judge: Judge | None = None,
    target: Target | None = None,
    baseline: str | Path | Baseline | None = None,
    max_regression: float = DEFAULT_MAX_REGRESSION,
    max_case_drop: float = DEFAULT_MAX_CASE_DROP,
) -> RunResult:
    loaded = load_suite(suite) if isinstance(suite, (str, Path)) else suite
    runner = SuiteRunner(loaded, options, judge=judge, target=target)
    try:
        result = await runner.run_all()
    finally:
        await runner.aclose()
    if baseline is not None:
        baseline_path = None if isinstance(baseline, Baseline) else str(baseline)
        base = baseline if isinstance(baseline, Baseline) else Baseline.load(baseline)
        result.comparison = compare(
            result,
            base,
            max_regression=max_regression,
            max_case_drop=max_case_drop,
            baseline_path=baseline_path,
        )
    return result


def run_suite(
    suite: str | Path | Suite | LoadedSuite,
    options: RunOptions | None = None,
    *,
    judge: Judge | None = None,
    target: Target | None = None,
    baseline: str | Path | Baseline | None = None,
    max_regression: float = DEFAULT_MAX_REGRESSION,
    max_case_drop: float = DEFAULT_MAX_CASE_DROP,
    **option_overrides: Any,
) -> RunResult:
    """Run a suite synchronously.

    Keyword arguments not listed here are :class:`RunOptions` fields, for example
    ``run_suite("suite.yaml", judge_model="mock", cache_mode="off")``.
    """
    if option_overrides:
        base = options or RunOptions()
        options = RunOptions(**{**base.__dict__, **option_overrides})
    return asyncio.run(
        run_suite_async(
            suite,
            options,
            judge=judge,
            target=target,
            baseline=baseline,
            max_regression=max_regression,
            max_case_drop=max_case_drop,
        )
    )


def compute_exit_code(result: RunResult, fail_on: FailOn = "both") -> ExitCode:
    summary = result.summary
    regressed = bool(result.comparison and result.comparison.regressed)
    if fail_on == "regressions":
        failing = regressed
    elif fail_on == "failures":
        failing = summary.failed > 0
    else:
        failing = summary.failed > 0 or regressed
    if failing:
        return ExitCode.FAILED
    if summary.errors > 0 or summary.budget_exhausted:
        return ExitCode.ERROR
    return ExitCode.OK
