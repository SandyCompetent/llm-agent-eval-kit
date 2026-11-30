"""Exception types shared across llm-agent-eval-kit."""

from __future__ import annotations


class LlmAgentEvalError(Exception):
    """Base class for every error raised by llm-agent-eval-kit."""


class ConfigError(LlmAgentEvalError):
    """The suite, CLI options or environment are invalid for this run."""


class JudgeError(LlmAgentEvalError):
    """A judge call failed or returned output that could not be used."""


class JudgeParseError(JudgeError):
    """The judge replied, but not with a usable ``{"score", "reasoning"}`` object."""


class CacheMissError(JudgeError):
    """``replay-only`` cache mode found no recorded verdict for a request."""
