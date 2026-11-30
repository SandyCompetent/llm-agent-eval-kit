"""Judge backed by LiteLLM, so one model string selects any provider.

Examples: ``anthropic/claude-sonnet-5``, ``openai/gpt-6-luna``,
``gemini/gemini-3.8-flash`` (Google AI Studio key), ``ollama_chat/llama3.1``.
Model names change often; check your provider's current list.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from llm_agent_eval_kit.errors import ConfigError, JudgeError, JudgeParseError
from llm_agent_eval_kit.judges.base import (
    PROMPT_VERSION,
    RETRY_PROMPT,
    JudgeRequest,
    JudgeVerdict,
    build_messages,
    normalise,
    parse_verdict,
)
from llm_agent_eval_kit.redact import redact
from llm_agent_eval_kit.schema import JudgeConfig

logger = logging.getLogger(__name__)

# Provider prefix -> environment variable LiteLLM reads the key from.
PROVIDER_KEYS = {
    "anthropic/": "ANTHROPIC_API_KEY",
    "openai/": "OPENAI_API_KEY",
    "gemini/": "GEMINI_API_KEY",
}
# Params that never change a verdict, so they stay out of cache keys.
_NON_SEMANTIC_PARAMS = frozenset({"api_key", "extra_headers", "headers", "timeout"})


def import_litellm() -> Any:
    # Use the pricing map bundled with the pinned LiteLLM version instead of fetching
    # it from GitHub on every import. Set LITELLM_LOCAL_MODEL_COST_MAP=False to opt out.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    try:
        import litellm
    except ImportError as exc:
        raise ConfigError(
            "LLM judges need the optional LiteLLM dependency: "
            "pip install 'llm-agent-eval-kit[litellm]' (or use --judge mock)"
        ) from exc
    litellm.suppress_debug_info = True
    return litellm


class LiteLLMJudge:
    cacheable = True

    def __init__(
        self,
        config: JudgeConfig,
        *,
        litellm_module: Any | None = None,
        prompt_version: str = PROMPT_VERSION,
        parse_retries: int = 1,
        require_credentials: bool = True,
    ) -> None:
        """``require_credentials=False`` is for replay-only runs that never call the model."""
        self.config = config
        self.model = config.model
        self.prompt_version = prompt_version
        self.parse_retries = parse_retries
        self.warnings: list[str] = []
        self._check_environment(require_credentials)
        self._litellm = litellm_module if litellm_module is not None else import_litellm()
        self._supported = self._supported_params()
        self._json_mode = self._supports("response_format")
        self._send_temperature = self._supports("temperature")
        self._send_max_tokens = self._supports("max_tokens")
        if not self._send_temperature:
            self.warnings.append(
                f"{self.model} does not accept 'temperature'; judging without it, so verdicts "
                "may vary more between runs"
            )
        if not self._send_max_tokens:
            self.warnings.append(f"{self.model} does not accept 'max_tokens'; sending without it")

    # ------------------------------------------------------------------ setup

    def _check_environment(self, require_credentials: bool) -> None:
        model, params = self.model, self.config.params
        if model.startswith("gemini-"):
            self.warnings.append(
                f"model {model!r} has no provider prefix, so LiteLLM routes it to Vertex AI "
                "(needs GCP credentials). For a Google AI Studio API key use "
                f"'gemini/{model}'."
            )
        if not require_credentials or "api_key" in params or "mock_response" in params:
            return
        for prefix, env_var in PROVIDER_KEYS.items():
            if model.startswith(prefix) and not os.environ.get(env_var):
                raise ConfigError(
                    f"judge model {model!r} needs {env_var} in the environment "
                    "(or use --judge mock for a key-free run)"
                )

    def _supported_params(self) -> set[str] | None:
        """OpenAI-style params LiteLLM says this model accepts; None if it does not know."""
        try:
            supported = self._litellm.get_supported_openai_params(model=self.model)
        except Exception:
            return None
        return set(supported) if supported else None

    def _supports(self, param: str) -> bool:
        if self._supported is None:
            # Unknown model: send the basics, but only use JSON mode when it is known to work.
            return param != "response_format"
        return param in self._supported

    def identity(self) -> dict[str, Any]:
        params = {k: v for k, v in self.config.params.items() if k not in _NON_SEMANTIC_PARAMS}
        return {
            "model": self.model,
            "prompt_version": self.prompt_version,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "params": params,
        }

    # ------------------------------------------------------------------ judging

    async def evaluate(self, request: JudgeRequest) -> JudgeVerdict:
        messages: list[dict[str, str]] = build_messages(request)
        prompt_tokens = completion_tokens = 0
        cost: float | None = None
        last_error: JudgeParseError | None = None

        for _attempt in range(self.parse_retries + 1):
            response = await self._complete(messages)
            content = _content(response)
            usage = getattr(response, "usage", None)
            prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            call_cost = self._cost(response)
            if call_cost is not None:
                cost = (cost or 0.0) + call_cost
            try:
                raw, reasoning = parse_verdict(content)
            except JudgeParseError as exc:
                last_error = exc
                messages = [
                    *messages,
                    {"role": "assistant", "content": content or ""},
                    {"role": "user", "content": RETRY_PROMPT},
                ]
                continue
            return JudgeVerdict(
                score=normalise(raw),
                raw_score=raw,
                reasoning=reasoning,
                model=self.model,
                prompt_version=self.prompt_version,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
            )
        attempts = self.parse_retries + 1
        raise JudgeError(f"unusable judge reply after {attempts} attempt(s): {last_error}")

    async def _complete(self, messages: list[dict[str, str]]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.config.timeout_s,
            "num_retries": self.config.num_retries,
        }
        if self._send_temperature:
            kwargs["temperature"] = self.config.temperature
        if self._send_max_tokens:
            kwargs["max_tokens"] = self.config.max_tokens
        kwargs.update(self.config.params)  # explicit user params always win
        if self.config.api_base:
            kwargs["api_base"] = self.config.api_base
        if self._json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            return await self._litellm.acompletion(**kwargs)
        except Exception as exc:
            if self._json_mode and self._is_unsupported_params(exc):
                self._json_mode = False
                warning = (
                    f"{self.model} rejected JSON mode; falling back to prompt-only JSON "
                    "with parse-and-retry"
                )
                self.warnings.append(warning)
                logger.warning(warning)
                kwargs.pop("response_format", None)
                try:
                    return await self._litellm.acompletion(**kwargs)
                except Exception as retry_exc:
                    raise JudgeError(_describe(retry_exc)) from None
            raise JudgeError(_describe(exc)) from None

    def _is_unsupported_params(self, exc: Exception) -> bool:
        error_type = getattr(self._litellm, "UnsupportedParamsError", None)
        return isinstance(error_type, type) and isinstance(exc, error_type)

    def _cost(self, response: Any) -> float | None:
        try:
            value = self._litellm.completion_cost(completion_response=response)
        except Exception:  # model missing from the pricing map
            return None
        return float(value) if value is not None else None


def _content(response: Any) -> str | None:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _describe(exc: Exception) -> str:
    return redact(f"{type(exc).__name__}: {exc}")
