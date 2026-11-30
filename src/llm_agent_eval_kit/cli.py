"""``llm-agent-eval`` command line interface.

Exit codes: 0 all good, 1 failing cases or a regression, 2 configuration or
infrastructure problem (bad suite, judge error, cache miss, budget exhausted).
"""

from __future__ import annotations

import asyncio
import functools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

import click
from rich.console import Console

from llm_agent_eval_kit import __version__
from llm_agent_eval_kit.cache import DEFAULT_CACHE_PATH, CacheMode, JudgeCache
from llm_agent_eval_kit.errors import LlmAgentEvalError

F = TypeVar("F", bound=Callable[..., Any])

_CACHE_MODES = [mode.value for mode in CacheMode]


def _handle_errors(fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except LlmAgentEvalError as exc:
            click.echo(f"error: {exc}", err=True)
            sys.exit(2)
        except KeyboardInterrupt:
            click.echo("interrupted", err=True)
            sys.exit(130)

    return cast(F, wrapper)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="llm-agent-eval")
def main() -> None:
    """Regression-test LLM agents with YAML suites and any-model judges."""


# --------------------------------------------------------------------------- validate


@main.command()
@click.argument("suites", nargs=-1, required=True, type=click.Path(path_type=Path))
@_handle_errors
def validate(suites: tuple[Path, ...]) -> None:
    """Check suite files without running anything."""
    from llm_agent_eval_kit.loader import SuiteLoadError, load_suite

    failed = False
    for path in suites:
        try:
            loaded = load_suite(path)
        except SuiteLoadError as exc:
            failed = True
            for issue in exc.issues:
                click.echo(issue.format(), err=True)
            continue
        suite = loaded.suite
        click.echo(f"OK {path} ({len(suite.cases)} cases)")
        if suite.uses_judge and suite.judge is None:
            click.echo(
                f"warning: {path} uses llm_rubric but has no 'judge:' section; "
                "pass --judge MODEL when running it",
                err=True,
            )
    if failed:
        sys.exit(2)


# --------------------------------------------------------------------------- run


@main.command()
@click.argument("suite", type=click.Path(path_type=Path))
@click.option(
    "--judge",
    "judge_model",
    metavar="MODEL",
    help="Override the judge model, e.g. "
    "gemini/gemini-3.5-flash-lite, anthropic/claude-sonnet-5, ollama_chat/llama3.1, mock.",
)
@click.option("--judge-api-base", metavar="URL", help="Judge endpoint, e.g. a remote Ollama URL.")
@click.option(
    "--cache",
    "cache_mode",
    type=click.Choice(_CACHE_MODES),
    default="read-write",
    show_default=True,
    help="Judge response cache mode.",
)
@click.option(
    "--cache-path", type=click.Path(path_type=Path), default=DEFAULT_CACHE_PATH, show_default=True
)
@click.option(
    "--max-judge-calls", type=click.IntRange(min=0), help="Stop judging after N live calls."
)
@click.option(
    "--max-cost-usd",
    type=click.FloatRange(min=0),
    help="Stop judging once the estimated spend reaches this amount.",
)
@click.option("--concurrency", type=click.IntRange(1, 64), help="Cases run in parallel.")
@click.option(
    "--judge-failed/--no-judge-failed",
    default=False,
    show_default=True,
    help="Still call the judge when a deterministic assertion already failed.",
)
@click.option(
    "--case",
    "case_ids",
    multiple=True,
    metavar="PATTERN",
    help="Only run case ids matching this glob. Repeatable.",
)
@click.option("--tag", "tags", multiple=True, help="Only run cases with this tag. Repeatable.")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=Path("results.json"),
    show_default=True,
    help="Where to write the JSON results.",
)
@click.option("--html", "html_path", type=click.Path(path_type=Path), help="Write an HTML report.")
@click.option("--junit", "junit_path", type=click.Path(path_type=Path), help="Write JUnit XML.")
@click.option(
    "--md",
    "md_path",
    type=click.Path(path_type=Path),
    help="Write a Markdown summary (appends, so $GITHUB_STEP_SUMMARY works).",
)
@click.option(
    "--baseline",
    "baseline_path",
    type=click.Path(exists=True, path_type=Path),
    help="Compare against a saved baseline.",
)
@click.option(
    "--max-regression",
    type=click.FloatRange(0, 1),
    default=0.05,
    show_default=True,
    help="Allowed drop in the mean score before it counts as a regression.",
)
@click.option(
    "--max-case-drop",
    type=click.FloatRange(0, 1),
    default=0.25,
    show_default=True,
    help="Allowed drop in a single passing case's score (0.25 = one judge point).",
)
@click.option(
    "--fail-on",
    type=click.Choice(["failures", "regressions", "both"]),
    default="both",
    show_default=True,
    help="What makes the run exit 1.",
)
@click.option(
    "--save-baseline", type=click.Path(path_type=Path), help="Save this run as the new baseline."
)
@click.option("-q", "--quiet", is_flag=True, help="Only print the summary.")
@_handle_errors
def run(
    suite: Path,
    judge_model: str | None,
    judge_api_base: str | None,
    cache_mode: str,
    cache_path: Path,
    max_judge_calls: int | None,
    max_cost_usd: float | None,
    concurrency: int | None,
    judge_failed: bool,
    case_ids: tuple[str, ...],
    tags: tuple[str, ...],
    output: Path,
    html_path: Path | None,
    junit_path: Path | None,
    md_path: Path | None,
    baseline_path: Path | None,
    max_regression: float,
    max_case_drop: float,
    fail_on: str,
    save_baseline: Path | None,
    quiet: bool,
) -> None:
    """Run SUITE against the agent and grade every case."""
    from llm_agent_eval_kit.baseline import Baseline
    from llm_agent_eval_kit.loader import load_suite
    from llm_agent_eval_kit.reports import render_console, write_html, write_junit, write_markdown
    from llm_agent_eval_kit.runner import RunOptions, compute_exit_code, run_suite_async

    if fail_on == "regressions" and baseline_path is None:
        raise click.UsageError("--fail-on regressions needs --baseline")

    loaded = load_suite(suite)
    options = RunOptions(
        judge_model=judge_model,
        judge_api_base=judge_api_base,
        cache_mode=CacheMode(cache_mode),
        cache_path=cache_path,
        max_judge_calls=max_judge_calls,
        max_cost_usd=max_cost_usd,
        concurrency=concurrency,
        skip_judge_on_fail=not judge_failed,
        case_ids=case_ids,
        tags=tags,
    )
    result = asyncio.run(
        run_suite_async(
            loaded,
            options,
            baseline=baseline_path,
            max_regression=max_regression,
            max_case_drop=max_case_drop,
        )
    )
    if not result.cases:
        click.echo("error: no cases matched --case/--tag filters", err=True)
        sys.exit(2)

    result.save(output)
    if html_path:
        write_html(result, html_path)
    if junit_path:
        write_junit(result, junit_path)
    if md_path:
        write_markdown(result, md_path, append=True)
    if save_baseline:
        Baseline.from_result(result).save(save_baseline)

    render_console(result, Console(), quiet=quiet)
    written = [str(p) for p in (output, html_path, junit_path, save_baseline) if p]
    click.echo(f"wrote {', '.join(written)}", err=True)
    sys.exit(int(compute_exit_code(result, fail_on)))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- report


@main.command()
@click.argument("results", type=click.Path(exists=True, path_type=Path), default="results.json")
@click.option("--html", "html_path", type=click.Path(path_type=Path))
@click.option("--junit", "junit_path", type=click.Path(path_type=Path))
@click.option("--md", "md_path", type=click.Path(path_type=Path))
@_handle_errors
def report(
    results: Path, html_path: Path | None, junit_path: Path | None, md_path: Path | None
) -> None:
    """Render reports from a saved results.json (prints to the terminal by default)."""
    from llm_agent_eval_kit.reports import render_console, write_html, write_junit, write_markdown
    from llm_agent_eval_kit.results import RunResult

    result = _load_results(results, RunResult)
    if html_path:
        write_html(result, html_path)
    if junit_path:
        write_junit(result, junit_path)
    if md_path:
        write_markdown(result, md_path, append=True)
    if not (html_path or junit_path or md_path):
        render_console(result, Console())
    else:
        written = [str(p) for p in (html_path, junit_path, md_path) if p]
        click.echo(f"wrote {', '.join(written)}")


def _load_results(path: Path, model: Any) -> Any:
    from pydantic import ValidationError

    try:
        return model.load(path)
    except (ValidationError, ValueError) as exc:
        raise click.ClickException(
            f"{path} is not a valid llm-agent-eval results file: {exc}"
        ) from None


# --------------------------------------------------------------------------- baseline


@main.group()
def baseline() -> None:
    """Save and compare baselines."""


@baseline.command("save")
@click.argument("results", type=click.Path(exists=True, path_type=Path), default="results.json")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=Path("baseline.json"),
    show_default=True,
)
@_handle_errors
def baseline_save(results: Path, output: Path) -> None:
    """Turn a results.json into a baseline file."""
    from llm_agent_eval_kit.baseline import Baseline
    from llm_agent_eval_kit.results import RunResult

    result = _load_results(results, RunResult)
    Baseline.from_result(result).save(output)
    click.echo(f"saved baseline for {len(result.cases)} cases to {output}")


@baseline.command("compare")
@click.argument("results", type=click.Path(exists=True, path_type=Path))
@click.argument("baseline_file", type=click.Path(exists=True, path_type=Path))
@click.option("--max-regression", type=click.FloatRange(0, 1), default=0.05, show_default=True)
@click.option("--max-case-drop", type=click.FloatRange(0, 1), default=0.25, show_default=True)
@_handle_errors
def baseline_compare(
    results: Path, baseline_file: Path, max_regression: float, max_case_drop: float
) -> None:
    """Compare a results.json with a baseline. Exits 1 on regression."""
    from llm_agent_eval_kit.baseline import Baseline, compare
    from llm_agent_eval_kit.reports.console import comparison_lines
    from llm_agent_eval_kit.results import RunResult

    result = _load_results(results, RunResult)
    comparison = compare(
        result,
        Baseline.load(baseline_file),
        max_regression=max_regression,
        max_case_drop=max_case_drop,
        baseline_path=str(baseline_file),
    )
    for line in comparison_lines(comparison):
        click.echo(line)
    sys.exit(1 if comparison.regressed else 0)


# --------------------------------------------------------------------------- cache


@main.group()
def cache() -> None:
    """Inspect or clear the judge response cache."""


@cache.command("stats")
@click.option(
    "--cache-path", type=click.Path(path_type=Path), default=DEFAULT_CACHE_PATH, show_default=True
)
def cache_stats(cache_path: Path) -> None:
    """Show what the cache holds."""
    if not cache_path.exists():
        click.echo(f"no cache at {cache_path}")
        return
    with JudgeCache(cache_path) as store:
        info = store.stats()
    click.echo(f"cache: {info['path']}")
    click.echo(f"entries: {info['entries']} ({info['size_bytes'] / 1024:.1f} KiB)")
    for model, count in info["models"].items():
        click.echo(f"  {model}: {count}")
    if info["oldest"]:
        click.echo(f"recorded: {info['oldest']} .. {info['newest']}")


@cache.command("clear")
@click.option(
    "--cache-path", type=click.Path(path_type=Path), default=DEFAULT_CACHE_PATH, show_default=True
)
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def cache_clear(cache_path: Path, yes: bool) -> None:
    """Delete every cached verdict (the next run calls the judge again)."""
    if not cache_path.exists():
        click.echo(f"no cache at {cache_path}")
        return
    if not yes:
        click.confirm(f"Delete all cached verdicts in {cache_path}?", abort=True)
    with JudgeCache(cache_path) as store:
        removed = store.clear()
    click.echo(f"removed {removed} cached verdicts")


if __name__ == "__main__":  # pragma: no cover
    main()
