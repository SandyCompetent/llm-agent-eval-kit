from __future__ import annotations

from typing import Any, Literal

import pytest

from llm_agent_eval_kit.assertions import (
    AssertionContext,
    AssertionRegistry,
    UnknownAssertionTypeError,
    default_registry,
    register_assertion,
)
from llm_agent_eval_kit.assertions.registry import normalise_check_result
from llm_agent_eval_kit.results import AssertionOutcome
from llm_agent_eval_kit.schema import AssertionConfig, Case


def run_check(
    spec: dict[str, Any], output: str, latency_ms: float | None = 5.0
) -> AssertionOutcome:
    config = default_registry.build(spec)
    case = Case(id="c", input="q", assertions=[config])
    ctx = AssertionContext(output=output, latency_ms=latency_ms, input="q", case=case)
    check = default_registry.get(config.type).check
    assert check is not None
    return normalise_check_result(config, check(config, ctx))


SCHEMA = {
    "type": "object",
    "required": ["status"],
    "properties": {"status": {"enum": ["ok", "done"]}, "n": {"type": "integer"}},
}

CASES = [
    # (assertion spec, output, expected pass, reason fragment)
    ({"type": "contains", "value": "30 days"}, "within 30 days", True, "contains '30 days'"),
    ({"type": "contains", "value": "30 Days"}, "within 30 days", False, "does not contain"),
    ({"type": "contains", "value": "30 Days", "case_sensitive": False}, "30 days", True, ""),
    ({"type": "contains", "value": "naïve"}, "a naïve café ☕", True, ""),
    ({"type": "contains", "value": "x"}, "", False, "does not contain"),
    ({"type": "not_contains", "value": "guarantee"}, "We GUARANTEE it", False, "forbidden"),
    ({"type": "not_contains", "value": "guarantee", "case_sensitive": True}, "GUARANTEE", True, ""),
    ({"type": "equals", "value": "yes"}, "  yes\n", True, "equals"),
    ({"type": "equals", "value": "yes", "strip": False}, " yes", False, "!="),
    ({"type": "equals", "value": "YES", "case_sensitive": False}, "yes", True, ""),
    ({"type": "starts_with", "value": "Sorry"}, "\n Sorry, no", True, ""),
    ({"type": "starts_with", "value": "Sorry", "strip": False}, " Sorry", False, "does not start"),
    ({"type": "regex", "pattern": r"\b3\s*-\s*5\b"}, "takes 3-5 days", True, "matched '3-5'"),
    ({"type": "regex", "pattern": "^hello$", "ignore_case": True}, "HELLO", True, ""),
    ({"type": "regex", "pattern": "^hello$"}, "", False, "no match"),
    ({"type": "json_valid"}, '{"a": 1}', True, "valid JSON"),
    ({"type": "json_valid"}, "{a: 1}", False, "not valid JSON"),
    ({"type": "json_valid"}, "", False, "not valid JSON"),
    ({"type": "json_schema", "schema": SCHEMA}, '{"status": "ok", "n": 2}', True, "matches"),
    ({"type": "json_schema", "schema": SCHEMA}, '{"status": "nope"}', False, "at status"),
    ({"type": "json_schema", "schema": SCHEMA}, '{"n": "two"}', False, "schema violation"),
    ({"type": "json_schema", "schema": SCHEMA}, "not json", False, "not valid JSON"),
    ({"type": "max_length", "value": 5}, "12345", True, "<= 5"),
    ({"type": "max_length", "value": 5}, "123456", False, "> 5"),
    ({"type": "max_length", "value": 0}, "", True, ""),
    ({"type": "max_latency_ms", "value": 10}, "x", True, "<= 10 ms"),
    ({"type": "max_latency_ms", "value": 1}, "x", False, "> 1 ms"),
]


@pytest.mark.parametrize(("spec", "output", "should_pass", "fragment"), CASES)
def test_builtin_assertions(
    spec: dict[str, Any], output: str, should_pass: bool, fragment: str
) -> None:
    outcome = run_check(spec, output)
    assert outcome.passed is should_pass, outcome.reason
    assert outcome.score == (1.0 if should_pass else 0.0)
    assert fragment in outcome.reason


def test_latency_not_measured_fails() -> None:
    outcome = run_check({"type": "max_latency_ms", "value": 10}, "x", latency_ms=None)
    assert outcome.status == "failed"
    assert "not measured" in outcome.reason


def test_long_values_are_shortened_in_reasons() -> None:
    outcome = run_check({"type": "equals", "value": "a" * 500}, "b" * 500)
    assert len(outcome.reason) < 200


def test_unknown_type() -> None:
    with pytest.raises(UnknownAssertionTypeError, match="known types: .*contains"):
        default_registry.build({"type": "nope"})


def test_llm_rubric_is_registered_as_judged() -> None:
    spec = default_registry.get("llm_rubric")
    assert spec.uses_judge
    assert spec.check is None


class WordCount(AssertionConfig):
    type: Literal["word_count"]
    max: int


def test_custom_registry_and_result_shapes() -> None:
    registry = AssertionRegistry()

    @register_assertion("word_count", WordCount, registry=registry)
    def check(config: WordCount, ctx: AssertionContext) -> tuple[bool, str]:
        words = len(ctx.output.split())
        return words <= config.max, f"{words} words"

    config = registry.build({"type": "word_count", "max": 2})
    assert isinstance(config, WordCount)
    # Re-registering the same function is a no-op; a different one is an error.
    registry.register("word_count", WordCount, check)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("word_count", WordCount, lambda c, x: True)

    assert normalise_check_result(config, True).status == "passed"
    assert normalise_check_result(config, (False, "too long")).reason == "too long"
    with pytest.raises(TypeError, match="expected AssertionOutcome"):
        normalise_check_result(config, "yes")  # type: ignore[arg-type]


def test_register_requires_config_subclass() -> None:
    registry = AssertionRegistry()
    with pytest.raises(TypeError):
        registry.register("bad", dict, lambda c, x: True)  # type: ignore[arg-type]
