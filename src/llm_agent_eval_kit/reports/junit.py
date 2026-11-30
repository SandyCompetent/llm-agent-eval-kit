"""JUnit XML for CI dashboards (GitHub, GitLab, Jenkins)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from llm_agent_eval_kit.results import RunResult

# XML 1.0 forbids most control characters; ElementTree does not strip them.
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _clean(text: str | None) -> str:
    return _INVALID_XML.sub("\ufffd", text or "")


def render_junit(result: RunResult) -> str:
    s = result.summary
    suites = ET.Element(
        "testsuites",
        name="llm-agent-eval",
        tests=str(s.total),
        failures=str(s.failed),
        errors=str(s.errors),
        time=f"{result.duration_s:.3f}",
    )
    suite = ET.SubElement(
        suites,
        "testsuite",
        name=_clean(result.suite),
        tests=str(s.total),
        failures=str(s.failed),
        errors=str(s.errors),
        skipped="0",
        time=f"{result.duration_s:.3f}",
        timestamp=result.started_at.isoformat(),
    )
    for case in result.cases:
        seconds = (case.latency_ms or 0) / 1000
        element = ET.SubElement(
            suite,
            "testcase",
            classname=_clean(result.suite),
            name=_clean(case.id),
            time=f"{seconds:.3f}",
        )
        details = "\n".join(
            f"[{a.status}] {a.type}: {a.reason}" for a in case.assertions if a.status != "passed"
        )
        if case.status == "failed":
            problem = case.first_problem
            message = f"{problem.type}: {problem.reason}" if problem else "failed"
            failure = ET.SubElement(element, "failure", message=_clean(message[:500]))
            failure.text = _clean(details)
        elif case.status == "error":
            message = case.error or (case.first_problem.reason if case.first_problem else "error")
            error = ET.SubElement(element, "error", message=_clean(message[:500]))
            error.text = _clean(details or case.error)
        ET.SubElement(element, "properties").append(
            ET.Element("property", name="score", value=f"{case.score:.4f}")
        )
        if case.output is not None:
            ET.SubElement(element, "system-out").text = _clean(case.output)
    ET.indent(suites)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(suites, encoding="unicode")


def write_junit(result: RunResult, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_junit(result) + "\n", encoding="utf-8")
    return target
