from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import pytest
from rich.console import Console

from llm_agent_eval_kit.baseline import Baseline, compare
from llm_agent_eval_kit.reports import render_console, render_html, render_junit, render_markdown
from llm_agent_eval_kit.results import (
    AssertionOutcome,
    CaseResult,
    JudgeSummary,
    RunResult,
    RunSummary,
)

HOSTILE = '<script>alert("x")</script> | `rm` [bold red]markup[/] \x07 & </pre>'


@pytest.fixture
def result() -> RunResult:
    now = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)
    cases = [
        CaseResult(
            id="ok-case",
            status="passed",
            score=1.0,
            input={"question": HOSTILE},
            output="fine",
            latency_ms=12.3,
            tags=["smoke"],
            assertions=[
                AssertionOutcome(
                    type="llm_rubric",
                    status="passed",
                    score=1.0,
                    reason="judge 1.00 >= 0.70: ok",
                    details={"model": "mock", "raw_score": 5, "cached": True},
                )
            ],
        ),
        CaseResult(
            id="bad-case",
            status="failed",
            score=0.0,
            input=HOSTILE,
            expected=HOSTILE,
            output=HOSTILE,
            latency_ms=3,
            assertions=[
                AssertionOutcome(type="contains", status="failed", score=0.0, reason=HOSTILE),
                AssertionOutcome(type="llm_rubric", status="skipped", reason="not judged"),
            ],
        ),
        CaseResult(id="err-case", status="error", score=0.0, input="x", error=HOSTILE),
    ]
    run = RunResult(
        tool_version="0.1.0",
        suite="report-suite",
        suite_path="evals/x.eval.yaml",
        suite_hash="abc",
        judge=JudgeSummary(model="mock", prompt_version="mock-v1", config_hash="j"),
        started_at=now,
        finished_at=now,
        duration_s=1.2,
        cases=cases,
        summary=RunSummary(
            total=3,
            passed=1,
            failed=1,
            errors=1,
            pass_rate=0.33,
            mean_score=0.33,
            judge_calls=0,
            judge_cache_hits=1,
            est_cost_usd=0.0012,
        ),
        warnings=[HOSTILE],
    )
    base = Baseline.from_result(run)
    base.cases["ok-case"].score = 1.0
    base.cases["bad-case"].status = "passed"
    base.cases["bad-case"].score = 0.9
    run.comparison = compare(run, base, baseline_path="baseline.json")
    return run


def test_html_escapes_everything_and_blocks_scripts(result: RunResult) -> None:
    page = render_html(result)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "default-src 'none'" in page
    assert page.count("</pre>") == page.count("<pre>")  # hostile </pre> was escaped
    assert "Regression detected" in page
    assert "bad-case" in page
    assert "0.90 (passed)" in page
    assert "judge calls (live / cached)" in page
    assert "http" not in page.split("<body>")[1].split("</h1>")[0]  # no external assets
    assert "<link" not in page
    assert "src=" not in page


def test_junit_is_valid_xml(result: RunResult) -> None:
    root = ET.fromstring(render_junit(result).encode("utf-8"))
    suite = root.find("testsuite")
    assert suite is not None
    assert suite.get("tests") == "3"
    assert suite.get("failures") == "1"
    assert suite.get("errors") == "1"
    cases = {c.get("name"): c for c in suite.iter("testcase")}
    assert cases["ok-case"].find("failure") is None
    failure = cases["bad-case"].find("failure")
    assert failure is not None
    assert "<script>" in (failure.get("message") or "")
    assert cases["err-case"].find("error") is not None


def test_markdown_escapes_tables_and_html(result: RunResult) -> None:
    md = render_markdown(result)
    assert "<script>" not in md
    assert "\\|" in md
    rows = [line for line in md.splitlines() if line.startswith("| ❌ |")]
    assert len(rows) == 1
    assert rows[0].count(" | ") == 3  # pipes inside the reason are escaped
    assert "**REGRESSION**" in md
    assert "newly failing: bad-case: 0.90 → 0.00" in md


def test_console_does_not_interpret_markup(result: RunResult) -> None:
    buffer = io.StringIO()
    render_console(result, Console(file=buffer, width=200, force_terminal=False))
    text = buffer.getvalue()
    assert "[bold red]markup[/]" in text
    assert "1/3 passed · 1 failed · 1 errors" in text
    assert "judge mock · judge calls: 0 (all cached) · est. cost $0.0012" in text
    assert "REGRESSION" in text


def test_console_quiet_mode(result: RunResult) -> None:
    buffer = io.StringIO()
    render_console(result, Console(file=buffer, width=200), quiet=True)
    assert "ok-case" not in buffer.getvalue()
    assert "1/3 passed" in buffer.getvalue()
