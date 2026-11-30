"""Markdown summary, for example for ``$GITHUB_STEP_SUMMARY`` or a PR comment."""

from __future__ import annotations

import html
from pathlib import Path

from llm_agent_eval_kit.reports.console import case_detail, comparison_lines, summary_lines
from llm_agent_eval_kit.results import RunResult

_ICON = {"passed": "✅", "failed": "❌", "error": "⚠️"}


def _cell(text: str) -> str:
    """Escape text for a table cell: no HTML, no column breaks, no line breaks."""
    text = html.escape(" ".join(text.split()), quote=False)
    return text.replace("|", "\\|").replace("`", "\\`")


def render_markdown(result: RunResult) -> str:
    lines = [f"### llm-agent-eval · {_cell(result.suite)}", ""]
    lines += [f"- {_cell(line)}" for line in summary_lines(result)]
    if result.comparison is not None:
        comparison = comparison_lines(result.comparison)
        lines += ["", f"**{_cell(comparison[-1].strip())}**", ""]
        lines += [f"- {_cell(line.strip())}" for line in comparison[:-1]]
    lines += ["", "| | case | score | details |", "|---|---|---:|---|"]
    for case in result.cases:
        lines.append(
            f"| {_ICON[case.status]} | {_cell(case.id)} | {case.score:.2f} | "
            f"{_cell(case_detail(case, limit=140))} |"
        )
    for warning in result.warnings:
        lines.append(f"\n> warning: {_cell(warning)}")
    return "\n".join(lines) + "\n"


def write_markdown(result: RunResult, path: str | Path, *, append: bool = False) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a" if append else "w", encoding="utf-8") as handle:
        handle.write(render_markdown(result))
    return target
