"""Registry that maps an assertion ``type`` to its config model and check function.

Register a custom assertion::

    from typing import Literal
    from llm_agent_eval_kit import register_assertion
    from llm_agent_eval_kit.schema import AssertionConfig

    class MentionsBrand(AssertionConfig):
        type: Literal["mentions_brand"]
        brand: str

    @register_assertion("mentions_brand", MentionsBrand)
    def check(config: MentionsBrand, ctx):
        return config.brand in ctx.output, f"looked for {config.brand!r}"

Then list the module under ``plugins:`` in the suite, or expose it through the
``llm_agent_eval_kit.assertions`` entry point group.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar, Union

from llm_agent_eval_kit.results import AssertionOutcome
from llm_agent_eval_kit.schema import AssertionConfig, Case

ENTRY_POINT_GROUP = "llm_agent_eval_kit.assertions"

CheckResult = Union[AssertionOutcome, bool, tuple[bool, str]]  # noqa: UP007
CheckFn = Callable[[Any, "AssertionContext"], CheckResult]
F = TypeVar("F", bound=CheckFn)


@dataclass(frozen=True)
class AssertionContext:
    """What a check function can see about the case it is checking."""

    output: str
    latency_ms: float | None
    input: str | dict[str, Any]
    case: Case
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AssertionSpec:
    name: str
    config_model: type[AssertionConfig]
    check: CheckFn | None
    uses_judge: bool = False


class UnknownAssertionTypeError(KeyError):
    def __str__(self) -> str:  # KeyError quotes its message by default
        return str(self.args[0])


class AssertionRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, AssertionSpec] = {}
        self._entry_points_loaded = False

    def register(
        self,
        name: str,
        config_model: type[AssertionConfig],
        check: CheckFn | None = None,
        *,
        uses_judge: bool = False,
        replace: bool = False,
    ) -> None:
        if not issubclass(config_model, AssertionConfig):
            raise TypeError("config_model must subclass llm_agent_eval_kit.schema.AssertionConfig")
        if check is None and not uses_judge:
            raise ValueError(f"assertion {name!r} needs a check function")
        if name in self._specs and not replace:
            existing = self._specs[name]
            if existing.config_model is config_model and existing.check is check:
                return  # re-importing the same plugin module is harmless
            raise ValueError(f"assertion type {name!r} is already registered")
        self._specs[name] = AssertionSpec(name, config_model, check, uses_judge)

    def get(self, name: str) -> AssertionSpec:
        try:
            return self._specs[name]
        except KeyError:
            known = ", ".join(sorted(self._specs))
            raise UnknownAssertionTypeError(
                f"unknown assertion type {name!r} (known types: {known})"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._specs)

    def build(self, data: Mapping[str, Any]) -> AssertionConfig:
        """Validate a raw mapping into the config model registered for its ``type``."""
        type_name = data.get("type")
        if not isinstance(type_name, str):
            raise UnknownAssertionTypeError("assertion is missing a string 'type' field")
        return self.get(type_name).config_model.model_validate(dict(data))

    def load_entry_points(self) -> None:
        """Import third-party assertion plugins once per process."""
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
            loaded = entry_point.load()
            if callable(loaded):
                loaded(self)


default_registry = AssertionRegistry()


def register_assertion(
    name: str,
    config_model: type[AssertionConfig],
    *,
    replace: bool = False,
    registry: AssertionRegistry | None = None,
) -> Callable[[F], F]:
    """Decorator that registers ``fn(config, ctx)`` as the check for ``name``.

    The function may return an :class:`AssertionOutcome`, a ``bool`` or a
    ``(bool, reason)`` tuple.
    """

    def decorator(fn: F) -> F:
        (registry or default_registry).register(name, config_model, fn, replace=replace)
        return fn

    return decorator


def normalise_check_result(config: AssertionConfig, result: CheckResult) -> AssertionOutcome:
    if isinstance(result, AssertionOutcome):
        return result
    if isinstance(result, bool):
        return AssertionOutcome(
            type=config.type,
            status="passed" if result else "failed",
            score=1.0 if result else 0.0,
            reason="passed" if result else "failed",
        )
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], bool)
        and isinstance(result[1], str)
    ):
        ok, reason = result
        return AssertionOutcome(
            type=config.type,
            status="passed" if ok else "failed",
            score=1.0 if ok else 0.0,
            reason=reason,
        )
    raise TypeError(
        f"check for {config.type!r} returned {type(result).__name__}; "
        "expected AssertionOutcome, bool or (bool, str)"
    )
