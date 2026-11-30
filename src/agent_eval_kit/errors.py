"""Exception types shared across agent-eval-kit."""

from __future__ import annotations


class AgentEvalError(Exception):
    """Base class for every error raised by agent-eval-kit."""


class ConfigError(AgentEvalError):
    """The suite, CLI options or environment are invalid for this run."""


class JudgeError(AgentEvalError):
    """A judge call failed or returned output that could not be used."""


class JudgeParseError(JudgeError):
    """The judge replied, but not with a usable ``{"score", "reasoning"}`` object."""


class CacheMissError(JudgeError):
    """``replay-only`` cache mode found no recorded verdict for a request."""
