from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from llm_agent_eval_kit.loader import SuiteLoadError, load_suite, load_suite_from_dict
from llm_agent_eval_kit.schema import ContainsAssertion, HttpTargetConfig, LlmRubricAssertion

VALID = """
suite: demo
target:
  type: callable
  ref: fake_agent:echo
judge:
  model: mock
cases:
  - id: first
    input: hello
    tags: [smoke]
    assertions:
      - type: contains
        value: hello
      - type: llm_rubric
        rubric: says hello
  - id: second
    input: {question: hi}
    assertions:
      - type: json_valid
"""


def errors_of(path: Path) -> list[str]:
    with pytest.raises(SuiteLoadError) as info:
        load_suite(path)
    return [issue.format().replace(str(path), "suite.yaml") for issue in info.value.issues]


def test_valid_suite_loads(write_suite: Callable[..., Path]) -> None:
    loaded = load_suite(write_suite(VALID))
    suite = loaded.suite
    assert suite.suite == "demo"
    assert [c.id for c in suite.cases] == ["first", "second"]
    assert isinstance(suite.cases[0].assertions[0], ContainsAssertion)
    assert isinstance(suite.cases[0].assertions[1], LlmRubricAssertion)
    assert suite.cases[0].assertions[1].threshold == 0.7
    assert suite.cases[1].input == {"question": "hi"}
    assert suite.uses_judge
    assert loaded.case_lines == {"first": 8, "second": 16}


def test_unknown_key_reports_line_and_case(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        VALID.replace("rubric: says hello", "rubric: says hello\n        treshold: 0.5")
    )
    assert errors_of(path) == [
        "suite.yaml:16: cases[0].assertions[1].treshold [case first]: "
        "Extra inputs are not permitted"
    ]


def test_top_level_typo(write_suite: Callable[..., Path]) -> None:
    path = write_suite(VALID.replace("suite: demo", "suite: demo\nconcurency: 2"))
    assert errors_of(path) == ["suite.yaml:2: concurency: Extra inputs are not permitted"]


def test_missing_required_fields(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        """
        suite: demo
        target:
          type: callable
          ref: fake_agent:echo
        cases:
          - id: no-input
            assertions:
              - type: contains
        """
    )
    assert errors_of(path) == [
        "suite.yaml:8: cases[0].assertions[0].value [case no-input]: Field required",
        "suite.yaml:6: cases[0].input [case no-input]: Field required",
    ]


def test_duplicate_ids_report_each_line(write_suite: Callable[..., Path]) -> None:
    path = write_suite(VALID.replace("id: second", "id: first"))
    assert errors_of(path) == [
        "suite.yaml:16: cases[1].id [case first]: "
        "duplicate case id 'first' (first used by cases[0])"
    ]


def test_unknown_assertion_type(write_suite: Callable[..., Path]) -> None:
    path = write_suite(VALID.replace("type: json_valid", "type: json_vaild"))
    (message,) = errors_of(path)
    assert message.startswith(
        "suite.yaml:19: cases[1].assertions[0].type [case second]: "
        "unknown assertion type 'json_vaild'"
    )
    assert "json_valid" in message


def test_invalid_regex_and_schema(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        """
        suite: demo
        target: {type: callable, ref: "fake_agent:echo"}
        cases:
          - id: c1
            input: x
            assertions:
              - type: regex
                pattern: "([unclosed"
              - type: json_schema
                schema: {type: not-a-type}
        """
    )
    errors = errors_of(path)
    assert errors[0].startswith("suite.yaml:8: cases[0].assertions[0].pattern [case c1]: ")
    assert "invalid regular expression" in errors[0]
    assert errors[1].startswith("suite.yaml:10: cases[0].assertions[1].schema [case c1]: ")
    assert "invalid JSON Schema" in errors[1]


def test_bad_target_type(write_suite: Callable[..., Path]) -> None:
    path = write_suite(VALID.replace("type: callable", "type: grpc"))
    (message,) = errors_of(path)
    assert message.startswith("suite.yaml:2: target: Input tag 'grpc'")


def test_http_target_field_error_skips_union_tag(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        VALID.replace("type: callable\n  ref: fake_agent:echo", "type: http\n  url: ftp://x")
    )
    (message,) = errors_of(path)
    assert message.startswith("suite.yaml:4: target.url: String should match pattern")


def test_yaml_syntax_error_has_line(write_suite: Callable[..., Path]) -> None:
    path = write_suite("suite: demo\ncases:\n  - id: a\n   input: [unclosed\n")
    (message,) = errors_of(path)
    assert message.startswith("suite.yaml:4: yaml:")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "suite.yaml: file: suite file is empty"),
        ("- just\n- a list\n", "suite.yaml:1: file: suite must be a YAML mapping"),
    ],
)
def test_empty_or_non_mapping(write_suite: Callable[..., Path], text: str, expected: str) -> None:
    path = write_suite(text) if text else write_suite("# only a comment\n")
    assert errors_of(path) == [expected]


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SuiteLoadError, match="cannot read suite"):
        load_suite(tmp_path / "nope.yaml")


class TestEnvInterpolation:
    TEXT = """
    suite: ${SUITE_NAME:-fallback}
    target:
      type: http
      url: ${AGENT_URL}
      headers:
        Authorization: "Bearer ${AGENT_TOKEN:-none}"
      timeout_s: ${TIMEOUT:-12}
    cases:
      - id: c1
        input: "literal $${NOT_A_VAR}"
        assertions: [{type: json_valid}]
    """

    def test_values_defaults_and_escapes(
        self, write_suite: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENT_URL", "https://agent.example/chat")
        monkeypatch.setenv("AGENT_TOKEN", "s3cr3t-token")
        monkeypatch.delenv("SUITE_NAME", raising=False)
        monkeypatch.setenv("TIMEOUT", "")
        suite = load_suite(write_suite(self.TEXT)).suite
        assert suite.suite == "fallback"
        assert isinstance(suite.target, HttpTargetConfig)
        assert suite.target.url == "https://agent.example/chat"
        assert suite.target.timeout_s == 12
        assert suite.target.headers["Authorization"].get_secret_value() == "Bearer s3cr3t-token"
        assert "s3cr3t" not in repr(suite.target)
        assert suite.cases[0].input == "literal ${NOT_A_VAR}"

    def test_missing_variable_is_an_error(
        self, write_suite: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AGENT_URL", raising=False)
        (message,) = errors_of(write_suite(self.TEXT))
        assert message.startswith("suite.yaml:4: env: environment variable AGENT_URL is not set")


def test_plugins_register_custom_assertions(
    write_suite: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "my_checks.py").write_text(
        "from typing import Literal\n"
        "from llm_agent_eval_kit import register_assertion\n"
        "from llm_agent_eval_kit.schema import AssertionConfig\n"
        "class Shouty(AssertionConfig):\n"
        "    type: Literal['shouty']\n"
        "@register_assertion('shouty', Shouty)\n"
        "def check(config, ctx):\n"
        "    return ctx.output.isupper(), 'all caps?'\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    path = write_suite(
        """
        suite: demo
        plugins: [my_checks]
        target: {type: callable, ref: "fake_agent:echo"}
        cases:
          - id: c1
            input: x
            assertions: [{type: shouty}]
        """
    )
    suite = load_suite(path).suite
    assert suite.cases[0].assertions[0].type == "shouty"


def test_bad_plugin_is_reported(write_suite: Callable[..., Path]) -> None:
    path = write_suite(VALID.replace("suite: demo", "suite: demo\nplugins: [no_such_plugin_mod]"))
    (message,) = errors_of(path)
    assert message.startswith("suite.yaml:2: plugins[0]: cannot import plugin 'no_such_plugin_mod'")


def test_load_from_dict() -> None:
    loaded = load_suite_from_dict(
        {
            "suite": "d",
            "target": {"type": "callable", "ref": "m:f"},
            "cases": [
                {"id": "a", "input": "x", "assertions": [{"type": "contains", "value": "x"}]}
            ],
        }
    )
    assert isinstance(loaded.suite.cases[0].assertions[0], ContainsAssertion)
    assert loaded.case_lines == {}
