from __future__ import annotations

import textwrap

import pytest

AGENT = textwrap.dedent(
    """
    def answer(question):
        if "refund" in question:
            return "Refunds within 30 days."
        return "I don't know."
    """
)

SUITE = textwrap.dedent(
    """
    suite: plugin-demo
    target: {type: callable, ref: "my_agent:answer"}
    judge: {model: mock}
    cases:
      - id: refund
        tags: [policy]
        input: "refund please"
        expected: "Refunds within 30 days"
        assertions:
          - {type: contains, value: "30 days"}
          - {type: llm_rubric, rubric: "mentions the window"}
      - id: unknown
        tags: [fallback]
        input: "weather?"
        assertions:
          - {type: contains, value: "sunny"}
    """
)


@pytest.fixture
def project(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.makepyfile(my_agent=AGENT)
    pytester.syspathinsert()
    (pytester.path / "eval_support.yaml").write_text(SUITE)
    (pytester.path / "ignored.yaml").write_text("not: an eval file\n")
    return pytester


def test_cases_become_items(project: pytest.Pytester) -> None:
    result = project.runpytest("-v", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            "*eval_support.yaml::refund PASSED*",
            "*eval_support.yaml::unknown FAILED*",
            "*case 'unknown' failed (score 0.00)*",
            "*[[]failed] 0.00 contains: output does not contain 'sunny'*",
            "*output: I don't know.*",
        ]
    )


def test_select_by_id_and_tag(project: pytest.Pytester) -> None:
    project.runpytest("-k", "refund").assert_outcomes(passed=1, deselected=1)
    project.runpytest("-k", "fallback").assert_outcomes(failed=1, deselected=1)
    project.runpytest("-m", "llm_agent_eval", "-k", "policy").assert_outcomes(
        passed=1, deselected=1
    )


def test_judge_override_option(project: pytest.Pytester) -> None:
    result = project.runpytest("--llm-agent-eval-judge", "mock/fail", "-k", "refund")
    result.assert_outcomes(failed=1, deselected=1)
    result.stdout.fnmatch_lines(["*llm_rubric: judge 0.00 < 0.70*"])


def test_invalid_suite_is_a_collection_error(pytester: pytest.Pytester) -> None:
    (pytester.path / "broken.eval.yaml").write_text(
        "suite: x\ntarget: {type: callable, ref: 'a:b'}\ncases: [{id: a, input: q}]\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(
        ["*broken.eval.yaml:3: cases[[]0].assertions [[]case a]: Field required*"]
    )


def test_runtime_config_error_is_reported(project: pytest.Pytester) -> None:
    (project.path / "eval_nojudge.yaml").write_text(
        SUITE.replace("judge: {model: mock}\n", "").replace("plugin-demo", "nojudge")
    )
    result = project.runpytest("eval_nojudge.yaml", "-k", "refund")
    result.assert_outcomes(failed=1, deselected=1)
    result.stdout.fnmatch_lines(["*llm-agent-eval: cases refund use llm_rubric but no judge*"])


def test_llm_agent_eval_fixture(project: pytest.Pytester) -> None:
    project.makepyfile(
        test_api=textwrap.dedent(
            """
            def test_suite_via_fixture(llm_agent_eval):
                result = llm_agent_eval("eval_support.yaml", case_ids=["refund"])
                assert result.summary.passed == 1
                assert result.cases[0].assertions[1].details["model"] == "mock"
            """
        )
    )
    project.runpytest("test_api.py").assert_outcomes(passed=1)


def test_plugin_can_be_disabled(project: pytest.Pytester) -> None:
    project.runpytest("-p", "no:llm_agent_eval_kit").assert_outcomes()
