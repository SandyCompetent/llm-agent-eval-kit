"""Built-in assertions that never call a model, so they cost nothing to run."""

from __future__ import annotations

import json
import re

import jsonschema

from llm_agent_eval_kit.assertions.registry import AssertionContext, default_registry
from llm_agent_eval_kit.results import AssertionOutcome
from llm_agent_eval_kit.schema import (
    AssertionConfig,
    ContainsAssertion,
    EqualsAssertion,
    JsonSchemaAssertion,
    JsonValidAssertion,
    LlmRubricAssertion,
    MaxLatencyAssertion,
    MaxLengthAssertion,
    NotContainsAssertion,
    RegexAssertion,
    StartsWithAssertion,
)


def _q(text: str, limit: int = 60) -> str:
    """Quote and shorten a value for use in a reason string."""
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return repr(text)


def _outcome(config: AssertionConfig, ok: bool, reason: str) -> AssertionOutcome:
    return AssertionOutcome(
        type=config.type,
        status="passed" if ok else "failed",
        score=1.0 if ok else 0.0,
        reason=reason,
    )


def _fold(text: str, case_sensitive: bool) -> str:
    return text if case_sensitive else text.casefold()


def check_contains(config: ContainsAssertion, ctx: AssertionContext) -> AssertionOutcome:
    found = _fold(config.value, config.case_sensitive) in _fold(ctx.output, config.case_sensitive)
    verb = "contains" if found else "does not contain"
    return _outcome(config, found, f"output {verb} {_q(config.value)}")


def check_not_contains(config: NotContainsAssertion, ctx: AssertionContext) -> AssertionOutcome:
    found = _fold(config.value, config.case_sensitive) in _fold(ctx.output, config.case_sensitive)
    verb = "contains forbidden text" if found else "does not contain"
    return _outcome(config, not found, f"output {verb} {_q(config.value)}")


def check_equals(config: EqualsAssertion, ctx: AssertionContext) -> AssertionOutcome:
    actual, expected = ctx.output, config.value
    if config.strip:
        actual, expected = actual.strip(), expected.strip()
    ok = _fold(actual, config.case_sensitive) == _fold(expected, config.case_sensitive)
    reason = "output equals expected value" if ok else f"output {_q(actual)} != {_q(expected)}"
    return _outcome(config, ok, reason)


def check_starts_with(config: StartsWithAssertion, ctx: AssertionContext) -> AssertionOutcome:
    actual = ctx.output.lstrip() if config.strip else ctx.output
    ok = _fold(actual, config.case_sensitive).startswith(_fold(config.value, config.case_sensitive))
    verb = "starts with" if ok else "does not start with"
    return _outcome(config, ok, f"output {verb} {_q(config.value)}")


def check_regex(config: RegexAssertion, ctx: AssertionContext) -> AssertionOutcome:
    flags = re.IGNORECASE if config.ignore_case else 0
    match = re.search(config.pattern, ctx.output, flags)
    if match:
        return _outcome(config, True, f"matched {_q(match.group(0))}")
    return _outcome(config, False, f"no match for /{config.pattern}/")


def _parse_json(output: str) -> tuple[object, str | None]:
    try:
        return json.loads(output), None
    except json.JSONDecodeError as exc:
        return None, f"output is not valid JSON ({exc.msg} at line {exc.lineno} col {exc.colno})"


def check_json_valid(config: JsonValidAssertion, ctx: AssertionContext) -> AssertionOutcome:
    _, error = _parse_json(ctx.output)
    return _outcome(config, error is None, error or "output is valid JSON")


def check_json_schema(config: JsonSchemaAssertion, ctx: AssertionContext) -> AssertionOutcome:
    data, error = _parse_json(ctx.output)
    if error:
        return _outcome(config, False, error)
    validator_cls = jsonschema.validators.validator_for(config.schema_)
    validator = validator_cls(config.schema_)
    best = jsonschema.exceptions.best_match(validator.iter_errors(data))  # type: ignore[arg-type]
    if best is None:
        return _outcome(config, True, "output matches the JSON schema")
    where = "/".join(str(p) for p in best.absolute_path) or "(root)"
    return _outcome(config, False, f"schema violation at {where}: {best.message}")


def check_max_length(config: MaxLengthAssertion, ctx: AssertionContext) -> AssertionOutcome:
    length = len(ctx.output)
    ok = length <= config.value
    return _outcome(config, ok, f"output length {length} {'<=' if ok else '>'} {config.value}")


def check_max_latency(config: MaxLatencyAssertion, ctx: AssertionContext) -> AssertionOutcome:
    if ctx.latency_ms is None:
        return _outcome(config, False, "latency was not measured")
    ok = ctx.latency_ms <= config.value
    sign = "<=" if ok else ">"
    return _outcome(config, ok, f"latency {ctx.latency_ms:.0f} ms {sign} {config.value:.0f} ms")


_BUILTINS = (
    ("contains", ContainsAssertion, check_contains),
    ("not_contains", NotContainsAssertion, check_not_contains),
    ("equals", EqualsAssertion, check_equals),
    ("starts_with", StartsWithAssertion, check_starts_with),
    ("regex", RegexAssertion, check_regex),
    ("json_valid", JsonValidAssertion, check_json_valid),
    ("json_schema", JsonSchemaAssertion, check_json_schema),
    ("max_length", MaxLengthAssertion, check_max_length),
    ("max_latency_ms", MaxLatencyAssertion, check_max_latency),
)

for _name, _model, _check in _BUILTINS:
    default_registry.register(_name, _model, _check)

# Graded by the judge in the runner, so it has no check function.
default_registry.register("llm_rubric", LlmRubricAssertion, uses_judge=True)
