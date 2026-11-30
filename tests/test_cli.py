from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from llm_agent_eval_kit.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the examples folder as the working directory."""
    shutil.copytree(EXAMPLES, tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_AGENT_EVAL_JUDGE", raising=False)
    monkeypatch.delenv("SUPPORT_BOT_VARIANT", raising=False)
    return tmp_path


SUITE = "examples/support_bot.eval.yaml"


def invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(main, list(args), catch_exceptions=False)
    return result.exit_code, result.output


def test_version() -> None:
    code, out = invoke("--version")
    assert code == 0
    assert "llm-agent-eval, version 0.1.0" in out


def test_validate_ok_and_error(workdir: Path) -> None:
    code, out = invoke("validate", SUITE)
    assert code == 0
    assert "OK examples/support_bot.eval.yaml (6 cases)" in out

    bad = workdir / "bad.yaml"
    bad.write_text("suite: x\ntarget: {type: callable, ref: 'a:b'}\ncases: []\n")
    code, out = invoke("validate", str(bad))
    assert code == 2
    assert "bad.yaml:3: cases: List should have at least 1 item" in out


def test_validate_warns_when_judge_missing(workdir: Path) -> None:
    path = workdir / "nojudge.yaml"
    path.write_text(
        "suite: x\ntarget: {type: callable, ref: 'a:b'}\n"
        "cases: [{id: a, input: q, assertions: [{type: llm_rubric, rubric: r}]}]\n"
    )
    code, out = invoke("validate", str(path))
    assert code == 0
    assert "has no 'judge:' section" in out


def test_run_writes_all_reports_and_passes(workdir: Path) -> None:
    code, out = invoke(
        "run",
        SUITE,
        "--html",
        "report.html",
        "--junit",
        "junit.xml",
        "--md",
        "summary.md",
        "--save-baseline",
        "baseline.json",
    )
    assert code == 0, out
    assert "6/6 passed" in out
    data = json.loads((workdir / "results.json").read_text())
    assert data["summary"]["passed"] == 6
    assert data["judge"]["model"] == "mock"
    for name in ("report.html", "junit.xml", "summary.md", "baseline.json"):
        assert (workdir / name).stat().st_size > 0


def test_regression_against_baseline_exits_1(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert invoke("run", SUITE, "-q", "--save-baseline", "baseline.json")[0] == 0
    monkeypatch.setenv("SUPPORT_BOT_VARIANT", "regressed")
    code, out = invoke("run", SUITE, "--baseline", "baseline.json", "-o", "after.json")
    assert code == 1
    assert "newly failing: refund-window: 1.00 → 0.00 (passed -> failed)" in out
    assert "REGRESSION" in out

    # The same comparison from saved files.
    code, out = invoke("baseline", "compare", "after.json", "baseline.json")
    assert code == 1
    assert "order-status-json" in out


def test_fail_on_regressions_tolerates_known_failures(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUPPORT_BOT_VARIANT", "regressed")
    invoke("run", SUITE, "-q", "--save-baseline", "baseline.json")
    code, _ = invoke("run", SUITE, "-q", "--baseline", "baseline.json")
    assert code == 1  # default --fail-on both
    code, _ = invoke("run", SUITE, "-q", "--baseline", "baseline.json", "--fail-on", "regressions")
    assert code == 0


def test_fail_on_regressions_requires_baseline(workdir: Path) -> None:
    code, out = invoke("run", SUITE, "--fail-on", "regressions")
    assert code == 2
    assert "--fail-on regressions needs --baseline" in out


def test_filters_and_no_match(workdir: Path) -> None:
    code, out = invoke("run", SUITE, "--case", "refund-*", "--tag", "returns")
    assert code == 0
    assert "1/1 passed" in out
    code, out = invoke("run", SUITE, "--case", "zzz")
    assert code == 2
    assert "no cases matched" in out


def test_config_errors_exit_2(workdir: Path) -> None:
    code, out = invoke("run", SUITE, "--judge", "mock/unknown")
    assert code == 2
    assert "error: unknown mock judge" in out
    code, out = invoke("run", "missing.yaml")
    assert code == 2
    assert "cannot read suite" in out


def test_report_and_baseline_save(workdir: Path) -> None:
    invoke("run", SUITE, "-q")
    code, out = invoke("report", "results.json", "--html", "r.html", "--md", "r.md")
    assert code == 0
    assert "wrote r.html, r.md" in out
    code, out = invoke("report")
    assert code == 0
    assert "support-bot" in out
    code, out = invoke("baseline", "save", "-o", "b.json")
    assert code == 0
    assert (
        json.loads((workdir / "b.json").read_text())["cases"]["refund-window"]["status"] == "passed"
    )


def test_report_rejects_non_results_file(workdir: Path) -> None:
    (workdir / "junk.json").write_text('{"hello": 1}')
    code, out = invoke("report", "junk.json")
    assert code == 1
    assert "not a valid llm-agent-eval results file" in out


def test_cache_commands(workdir: Path) -> None:
    from llm_agent_eval_kit.cache import JudgeCache
    from llm_agent_eval_kit.judges.base import JudgeVerdict

    path = workdir / "c.sqlite3"
    code, out = invoke("cache", "stats", "--cache-path", str(path))
    assert "no cache at" in out
    with JudgeCache(path) as cache:
        cache.put("k", JudgeVerdict(0.5, 3, "r", "gemini/x", "rubric-v1"))
    code, out = invoke("cache", "stats", "--cache-path", str(path))
    assert code == 0
    assert "entries: 1" in out
    assert "gemini/x: 1" in out
    code, out = invoke("cache", "clear", "--cache-path", str(path), "--yes")
    assert "removed 1 cached verdicts" in out
