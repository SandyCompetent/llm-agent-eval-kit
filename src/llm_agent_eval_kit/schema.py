"""Typed models for YAML eval suites.

Every model rejects unknown keys so a typo such as ``treshold`` fails loudly at load
time instead of silently using a default.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

import jsonschema
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    SerializeAsAny,
    ValidationError,
    field_validator,
    model_validator,
)

CASE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$"


class StrictModel(BaseModel):
    """Base model that forbids unknown keys."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- targets


class CallableTargetConfig(StrictModel):
    """Call a Python function ``module:function`` with the case input."""

    type: Literal["callable"]
    ref: str = Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
    timeout_s: float = Field(30.0, gt=0)


class HttpTargetConfig(StrictModel):
    """POST (or PUT) the case input as JSON and read the answer from the response."""

    type: Literal["http"]
    url: str = Field(pattern=r"^https?://")
    method: Literal["POST", "PUT"] = "POST"
    # SecretStr keeps header values out of reprs, dumps and reports.
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    body: dict[str, Any] = Field(default_factory=lambda: {"input": "{{input}}"})
    # Dotted path into the JSON response, e.g. "choices.0.message.content".
    # null means "use the raw response text".
    output_path: str | None = "output"
    timeout_s: float = Field(30.0, gt=0)
    retries: int = Field(1, ge=0, le=5)
    retry_backoff_s: float = Field(0.5, ge=0)


TargetConfig = Annotated[
    Union[CallableTargetConfig, HttpTargetConfig],  # noqa: UP007 - discriminated union
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- judge


class JudgeConfig(StrictModel):
    """Which model grades ``llm_rubric`` assertions.

    ``model`` is any LiteLLM model string (``anthropic/...``, ``openai/...``,
    ``gemini/...``, ``ollama_chat/...``) or ``mock`` for a key-free stand-in.
    """

    model: str = Field(min_length=1)
    temperature: float = Field(0.0, ge=0, le=2)
    max_tokens: int = Field(512, gt=0)
    api_base: str | None = None
    timeout_s: float = Field(60.0, gt=0)
    num_retries: int = Field(2, ge=0, le=10)
    # Passed straight to litellm.acompletion(); use for provider-specific options.
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_base", mode="before")
    @classmethod
    def _empty_api_base_is_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


# --------------------------------------------------------------------------- assertions


class AssertionConfig(StrictModel):
    """Base class for assertion configs. Subclasses narrow ``type`` to a literal."""

    type: str


class ContainsAssertion(AssertionConfig):
    type: Literal["contains"]
    value: str = Field(min_length=1)
    case_sensitive: bool = True


class NotContainsAssertion(AssertionConfig):
    type: Literal["not_contains"]
    value: str = Field(min_length=1)
    case_sensitive: bool = False


class EqualsAssertion(AssertionConfig):
    type: Literal["equals"]
    value: str
    strip: bool = True
    case_sensitive: bool = True


class StartsWithAssertion(AssertionConfig):
    type: Literal["starts_with"]
    value: str = Field(min_length=1)
    strip: bool = True
    case_sensitive: bool = True


class RegexAssertion(AssertionConfig):
    type: Literal["regex"]
    pattern: str = Field(min_length=1)
    ignore_case: bool = False

    @field_validator("pattern")
    @classmethod
    def _must_compile(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regular expression: {exc}") from None
        return value


class JsonValidAssertion(AssertionConfig):
    type: Literal["json_valid"]


class JsonSchemaAssertion(AssertionConfig):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["json_schema"]
    schema_: dict[str, Any] = Field(alias="schema")

    @field_validator("schema_")
    @classmethod
    def _must_be_valid_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        validator_cls = jsonschema.validators.validator_for(value)
        try:
            validator_cls.check_schema(value)
        except jsonschema.SchemaError as exc:
            raise ValueError(f"invalid JSON Schema: {exc.message}") from None
        return value


class MaxLengthAssertion(AssertionConfig):
    type: Literal["max_length"]
    value: int = Field(ge=0)


class MaxLatencyAssertion(AssertionConfig):
    type: Literal["max_latency_ms"]
    value: float = Field(gt=0)


class LlmRubricAssertion(AssertionConfig):
    type: Literal["llm_rubric"]
    rubric: str = Field(min_length=1)
    threshold: float = Field(0.7, ge=0, le=1)


# --------------------------------------------------------------------------- cases & suite


class Case(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN, max_length=128)
    input: str | dict[str, Any]
    # Optional reference answer shown to the judge.
    expected: str | None = None
    tags: list[str] = Field(default_factory=list)
    assertions: list[SerializeAsAny[AssertionConfig]] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("assertions", mode="before")
    @classmethod
    def _build_assertions(cls, value: Any) -> Any:
        """Turn raw dicts into the registered config model for their ``type``.

        The YAML loader does this itself (to report precise line numbers); this
        path covers suites built from Python dicts.
        """
        if not isinstance(value, list):
            return value
        from llm_agent_eval_kit.assertions.registry import (
            UnknownAssertionTypeError,
            default_registry,
        )

        built: list[Any] = []
        for item in value:
            if not isinstance(item, dict):
                built.append(item)
                continue
            try:
                built.append(default_registry.build(item))
            except UnknownAssertionTypeError as exc:
                raise ValueError(str(exc)) from None
            except ValidationError as exc:
                messages = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc']) or 'assertion'}: {err['msg']}"
                    for err in exc.errors()
                )
                raise ValueError(f"invalid {item.get('type')!r} assertion: {messages}") from None
        return built

    @property
    def uses_judge(self) -> bool:
        return any(isinstance(a, LlmRubricAssertion) for a in self.assertions)


class Suite(StrictModel):
    suite: str = Field(min_length=1)
    description: str | None = None
    # Python modules imported before validation; use them to register custom assertions.
    plugins: list[str] = Field(default_factory=list)
    target: TargetConfig
    judge: JudgeConfig | None = None
    concurrency: int = Field(4, ge=1, le=64)
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_ids(self) -> Suite:
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in self.cases:
            if case.id in seen and case.id not in duplicates:
                duplicates.append(case.id)
            seen.add(case.id)
        if duplicates:
            raise ValueError(f"duplicate case ids: {', '.join(duplicates)}")
        return self

    @property
    def uses_judge(self) -> bool:
        return any(case.uses_judge for case in self.cases)
