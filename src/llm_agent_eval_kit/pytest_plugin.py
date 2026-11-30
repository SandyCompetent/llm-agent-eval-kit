"""pytest plugin: every case in ``eval_*.yaml`` / ``*.eval.yaml`` becomes a test item.

Registered through the ``pytest11`` entry point, so installing the package is enough::

    pytest evals/                         # run every case as a test
    pytest evals/ -k refund               # select by case id or tag
    pytest evals/ --llm-agent-eval-judge mock # override the judge

Disable it with ``-p no:llm_agent_eval_kit``. Heavy imports happen lazily so the
plugin costs almost nothing in projects that have no eval files.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from llm_agent_eval_kit.loader import LoadedSuite
    from llm_agent_eval_kit.results import CaseResult, RunResult
    from llm_agent_eval_kit.runner import RunOptions, SuiteRunner
    from llm_agent_eval_kit.schema import Case

_RUNNERS_KEY = pytest.StashKey[list["_FileRunner"]]()
_EVAL_SUFFIXES = (".eval.yaml", ".eval.yml")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm-agent-eval", "llm-agent-eval-kit YAML suites")
    group.addoption("--llm-agent-eval-judge", metavar="MODEL", help="Override the judge model.")
    group.addoption("--llm-agent-eval-judge-api-base", metavar="URL", help="Judge endpoint URL.")
    group.addoption(
        "--llm-agent-eval-cache",
        choices=["read-write", "replay-only", "off"],
        default="read-write",
        help="Judge response cache mode (default: read-write).",
    )
    group.addoption("--llm-agent-eval-cache-path", metavar="PATH", help="Judge cache file.")
    group.addoption("--llm-agent-eval-max-judge-calls", type=int, metavar="N")
    group.addoption("--llm-agent-eval-max-cost-usd", type=float, metavar="USD")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "llm_agent_eval: a case collected from an llm-agent-eval YAML suite"
    )
    config.stash[_RUNNERS_KEY] = []


def pytest_unconfigure(config: pytest.Config) -> None:
    for runner in config.stash.get(_RUNNERS_KEY, []):
        runner.close()


def is_eval_file(path: Path) -> bool:
    name = path.name
    return name.endswith(_EVAL_SUFFIXES) or (
        name.startswith("eval_") and path.suffix in (".yaml", ".yml")
    )


def pytest_collect_file(parent: pytest.Collector, file_path: Path) -> pytest.Collector | None:
    if is_eval_file(file_path):
        return EvalFile.from_parent(parent, path=file_path)
    return None


def options_from_config(config: pytest.Config) -> RunOptions:
    from llm_agent_eval_kit.cache import DEFAULT_CACHE_PATH, CacheMode
    from llm_agent_eval_kit.runner import RunOptions

    cache_path = config.getoption("--llm-agent-eval-cache-path")
    return RunOptions(
        judge_model=config.getoption("--llm-agent-eval-judge"),
        judge_api_base=config.getoption("--llm-agent-eval-judge-api-base"),
        cache_mode=CacheMode(config.getoption("--llm-agent-eval-cache")),
        cache_path=Path(cache_path) if cache_path else Path(config.rootpath) / DEFAULT_CACHE_PATH,
        max_judge_calls=config.getoption("--llm-agent-eval-max-judge-calls"),
        max_cost_usd=config.getoption("--llm-agent-eval-max-cost-usd"),
    )


class _FileRunner:
    """One SuiteRunner and one event loop per YAML file, shared by its items."""

    def __init__(self, loaded: LoadedSuite, options: RunOptions) -> None:
        from llm_agent_eval_kit.runner import SuiteRunner

        self.loop = asyncio.new_event_loop()
        self.runner: SuiteRunner = SuiteRunner(loaded, options)

    def run_case(self, case: Case) -> CaseResult:
        return self.loop.run_until_complete(self.runner.run_case(case))

    def close(self) -> None:
        if self.loop.is_closed():
            return
        try:
            self.loop.run_until_complete(self.runner.aclose())
        finally:
            self.loop.close()


class EvalCaseFailure(Exception):
    def __init__(self, result: CaseResult) -> None:
        super().__init__(result.id)
        self.result = result


class EvalFile(pytest.File):
    def collect(self) -> Iterator[pytest.Item]:
        from llm_agent_eval_kit.loader import load_suite

        self.loaded = load_suite(self.path)
        self._runner: _FileRunner | None = None
        for case in self.loaded.suite.cases:
            item = EvalItem.from_parent(self, name=case.id, case=case)
            item.add_marker(pytest.mark.llm_agent_eval)
            item.extra_keyword_matches.update(case.tags)
            yield item

    def runner(self) -> _FileRunner:
        if self._runner is None:
            self._runner = _FileRunner(self.loaded, options_from_config(self.config))
            self.config.stash[_RUNNERS_KEY].append(self._runner)
        return self._runner

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException]) -> Any:  # type: ignore[override]
        from llm_agent_eval_kit.errors import LlmAgentEvalError

        if isinstance(excinfo.value, LlmAgentEvalError):
            return str(excinfo.value)
        return super().repr_failure(excinfo)


class EvalItem(pytest.Item):
    def __init__(self, *, case: Case, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.case = case

    def runtest(self) -> None:
        parent = self.parent
        assert isinstance(parent, EvalFile)
        result = parent.runner().run_case(self.case)
        self.user_properties.append(("llm_agent_eval_score", result.score))
        if result.status != "passed":
            raise EvalCaseFailure(result)

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException]) -> Any:  # type: ignore[override]
        from llm_agent_eval_kit.errors import LlmAgentEvalError

        if isinstance(excinfo.value, EvalCaseFailure):
            return format_case_failure(excinfo.value.result)
        if isinstance(excinfo.value, LlmAgentEvalError):
            return f"llm-agent-eval: {excinfo.value}"
        return super().repr_failure(excinfo)

    def reportinfo(self) -> tuple[Path, int | None, str]:
        parent = self.parent
        line = parent.loaded.case_lines.get(self.case.id) if isinstance(parent, EvalFile) else None
        return self.path, (line - 1 if line else None), f"eval: {self.case.id}"


def format_case_failure(result: CaseResult) -> str:
    lines = [f"case {result.id!r} {result.status} (score {result.score:.2f})"]
    if result.error:
        lines.append(f"  target error: {result.error}")
    for outcome in result.assertions:
        score = f" {outcome.score:.2f}" if outcome.score is not None else ""
        lines.append(f"  [{outcome.status}]{score} {outcome.type}: {outcome.reason}")
    if result.output is not None:
        output = result.output if len(result.output) <= 500 else result.output[:499] + "…"
        lines.append(f"  output: {output}")
    return "\n".join(lines)


@pytest.fixture
def llm_agent_eval(request: pytest.FixtureRequest) -> Callable[..., RunResult]:
    """Run a suite from a Python test: ``result = llm_agent_eval("evals/x.eval.yaml")``.

    Keyword arguments are :class:`llm_agent_eval_kit.RunOptions` fields or
    ``baseline=`` / ``max_regression=``; command line ``--llm-agent-eval-*`` options
    provide the defaults.
    """
    from llm_agent_eval_kit.runner import run_suite

    defaults = options_from_config(request.config)

    def _run(suite: Any, **kwargs: Any) -> RunResult:
        return run_suite(suite, defaults, **kwargs)

    return _run
