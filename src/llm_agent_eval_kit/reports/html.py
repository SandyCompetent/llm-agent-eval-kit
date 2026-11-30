"""Self-contained HTML report: one file, inline CSS, no scripts, everything escaped."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from jinja2 import Environment, StrictUndefined

from llm_agent_eval_kit.results import RunResult

_env = Environment(autoescape=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)


def render_html(result: RunResult) -> str:
    source = (
        resources.files("llm_agent_eval_kit.reports") / "templates" / "report.html.j2"
    ).read_text(encoding="utf-8")
    template = _env.from_string(source)
    return template.render(result=result, s=result.summary, c=result.comparison)


def write_html(result: RunResult, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(result), encoding="utf-8")
    return target
