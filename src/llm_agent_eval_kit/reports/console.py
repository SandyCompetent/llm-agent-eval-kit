"""Terminal report. Agent and judge text is rendered as plain Text, never as markup."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from llm_agent_eval_kit.results import BaselineComparison, CaseResult, RunResult

_STATUS_STYLE = {"passed": "green", "failed": "red", "error": "yellow"}
_STATUS_LABEL = {"passed": "PASS", "failed": "FAIL", "error": "ERROR"}


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def case_detail(case: CaseResult, limit: int = 110) -> str:
    if case.error:
        return _shorten(f"target error: {case.error}", limit)
    problem = case.first_problem
    if problem is not None:
        return _shorten(f"{problem.type}: {problem.reason}", limit)
    judged = [a for a in case.assertions if a.type == "llm_rubric" and a.status == "passed"]
    if judged:
        return _shorten(judged[0].reason, limit)
    return f"{len(case.assertions)} assertion(s) passed"


def summary_lines(result: RunResult) -> list[str]:
    s = result.summary
    lines = [
        f"{s.passed}/{s.total} passed · {s.failed} failed · {s.errors} errors · "
        f"mean score {s.mean_score:.2f} · {result.duration_s:.1f}s"
    ]
    if result.judge is not None:
        if s.judge_calls == 0 and s.judge_cache_hits > 0:
            calls = "judge calls: 0 (all cached)"
        else:
            calls = f"judge calls: {s.judge_calls} live, {s.judge_cache_hits} cached"
        line = f"judge {result.judge.model} · {calls}"
        if s.prompt_tokens or s.completion_tokens:
            line += f" · tokens {s.prompt_tokens} in / {s.completion_tokens} out"
        if s.est_cost_usd is not None:
            line += f" · est. cost ${s.est_cost_usd:.4f}"
        lines.append(line)
    if s.budget_exhausted:
        lines.append(f"budget exhausted: {s.budget_reason}")
    if s.unjudged_cases:
        lines.append(f"not judged: {', '.join(s.unjudged_cases)}")
    return lines


def comparison_lines(comparison: BaselineComparison) -> list[str]:
    source = f" {comparison.baseline_path}" if comparison.baseline_path else ""
    lines = [
        f"baseline{source}: mean score "
        f"{comparison.mean_score_baseline:.2f} → {comparison.mean_score_current:.2f} "
        f"({comparison.mean_delta:+.2f}; tolerance {comparison.max_regression:.2f} on the mean, "
        f"{comparison.max_case_drop:.2f} per case)"
    ]
    for label, items in (
        ("newly failing", comparison.newly_failing),
        ("score drops", comparison.score_drops),
        ("newly passing", comparison.newly_passing),
    ):
        for delta in items:
            lines.append(f"  {label}: {delta.describe()}")
    if comparison.aggregate_regression:
        lines.append("  mean score dropped by more than the tolerance")
    if comparison.added:
        lines.append(f"  new cases (not in baseline): {', '.join(comparison.added)}")
    if comparison.removed:
        lines.append(f"  missing cases (in baseline only): {', '.join(comparison.removed)}")
    for warning in comparison.warnings:
        lines.append(f"  warning: {warning}")
    lines.append("  REGRESSION" if comparison.regressed else "  no regression")
    return lines


def render_console(
    result: RunResult, console: Console | None = None, *, quiet: bool = False
) -> None:
    console = console or Console()
    if not quiet:
        table = Table(
            title=Text(f"llm-agent-eval · {result.suite}"),
            box=box.SIMPLE_HEAVY if console.is_terminal else box.ASCII,
            show_lines=False,
            expand=False,
        )
        table.add_column("case", overflow="fold")
        table.add_column("status")
        table.add_column("score", justify="right")
        table.add_column("latency", justify="right")
        table.add_column("details", overflow="fold")
        for case in result.cases:
            latency = f"{case.latency_ms:.0f} ms" if case.latency_ms is not None else "-"
            table.add_row(
                Text(case.id),
                Text(_STATUS_LABEL[case.status], style=_STATUS_STYLE[case.status]),
                Text(f"{case.score:.2f}"),
                Text(latency),
                Text(case_detail(case)),
            )
        console.print(table)
    for line in summary_lines(result):
        console.print(Text(line))
    if result.comparison is not None:
        lines = comparison_lines(result.comparison)
        verdict_style = "bold red" if result.comparison.regressed else "green"
        for line in lines[:-1]:
            console.print(Text(line))
        console.print(Text(lines[-1], style=verdict_style))
    for warning in result.warnings:
        console.print(Text(f"warning: {warning}", style="yellow"))
