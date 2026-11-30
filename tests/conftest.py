from __future__ import annotations

import os
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

# Never fetch LiteLLM's remote pricing map during tests.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

pytest_plugins = ["pytester"]

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


@pytest.fixture
def write_suite(tmp_path: Path) -> Callable[..., Path]:
    """Write a YAML suite (dedented) into a temp dir and return its path."""

    def _write(text: str, name: str = "suite.yaml") -> Path:
        path = tmp_path / name
        path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
        return path

    return _write


@pytest.fixture
def agent_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A throwaway agent module importable as ``fake_agent``."""
    (tmp_path / "fake_agent.py").write_text(
        textwrap.dedent(
            """
            import asyncio
            import time

            def echo(value):
                return f"echo: {value}"

            async def async_echo(value):
                await asyncio.sleep(0)
                return f"async: {value}"

            def boom(value):
                raise RuntimeError("agent exploded")

            def as_dict(value):
                return {"answer": value, "n": 1}

            def slow(value):
                time.sleep(0.5)
                return "late"

            class Bot:
                async def __call__(self, value):
                    return f"bot: {value}"

            bot = Bot()
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return "fake_agent"
