"""Adapters that run one case input through the agent under test."""

from __future__ import annotations

from pathlib import Path

from llm_agent_eval_kit.schema import CallableTargetConfig, HttpTargetConfig
from llm_agent_eval_kit.targets.base import Target, TargetResult, to_text


def create_target(
    config: CallableTargetConfig | HttpTargetConfig, *, base_dir: Path | None = None
) -> Target:
    if isinstance(config, CallableTargetConfig):
        from llm_agent_eval_kit.targets.callable import CallableTarget

        return CallableTarget(config, base_dir=base_dir)
    from llm_agent_eval_kit.targets.http import HttpTarget

    return HttpTarget(config)


__all__ = ["Target", "TargetResult", "create_target", "to_text"]
