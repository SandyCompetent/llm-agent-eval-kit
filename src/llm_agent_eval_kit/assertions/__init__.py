"""Assertion registry and built-in checks."""

from llm_agent_eval_kit.assertions import deterministic as _deterministic  # registers built-ins
from llm_agent_eval_kit.assertions.registry import (
    AssertionContext,
    AssertionRegistry,
    AssertionSpec,
    UnknownAssertionTypeError,
    default_registry,
    register_assertion,
)

del _deterministic

__all__ = [
    "AssertionContext",
    "AssertionRegistry",
    "AssertionSpec",
    "UnknownAssertionTypeError",
    "default_registry",
    "register_assertion",
]
