from __future__ import annotations

import re
import subprocess
import sys

import pytest

import llm_agent_eval_kit


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", llm_agent_eval_kit.__version__)


def test_lazy_exports_resolve() -> None:
    for name in llm_agent_eval_kit.__all__:
        assert getattr(llm_agent_eval_kit, name) is not None


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError):
        _ = llm_agent_eval_kit.does_not_exist  # type: ignore[attr-defined]


def test_plugin_import_is_light() -> None:
    """Loading the pytest plugin must not import pydantic, httpx or litellm."""
    code = (
        "import sys, llm_agent_eval_kit.pytest_plugin; "
        "heavy = [m for m in ('pydantic', 'httpx', 'litellm', 'jinja2') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == ""
