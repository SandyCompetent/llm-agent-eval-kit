"""Load YAML suites into :class:`~llm_agent_eval_kit.schema.Suite` with precise error messages.

Errors carry the file, line and case id, for example::

    evals/support.eval.yaml:14: cases[1].assertions[0].treshold [case refund-window]:
    Extra inputs are not permitted

String values may use ``${VAR}`` or ``${VAR:-default}`` environment interpolation.
Write ``$${`` for a literal ``${``.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from llm_agent_eval_kit.assertions import UnknownAssertionTypeError, default_registry
from llm_agent_eval_kit.errors import LlmAgentEvalError
from llm_agent_eval_kit.schema import Suite

Loc = tuple[int | str, ...]

_ENV_PATTERN = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_STR_TAG = "tag:yaml.org,2002:str"


@dataclass(frozen=True)
class LoadIssue:
    file: str | None
    line: int | None
    location: str
    message: str
    case_id: str | None = None

    def format(self) -> str:
        prefix = ""
        if self.file:
            prefix = f"{self.file}:{self.line}: " if self.line else f"{self.file}: "
        case = f" [case {self.case_id}]" if self.case_id else ""
        return f"{prefix}{self.location}{case}: {self.message}"


class SuiteLoadError(LlmAgentEvalError):
    def __init__(self, issues: Sequence[LoadIssue]):
        self.issues = list(issues)
        super().__init__("\n".join(issue.format() for issue in self.issues))


@dataclass
class LoadedSuite:
    """A validated suite plus where it came from."""

    suite: Suite
    path: Path | None = None
    case_lines: dict[str, int] = field(default_factory=dict)

    @property
    def base_dir(self) -> Path:
        return self.path.parent if self.path else Path.cwd()


# --------------------------------------------------------------------------- public API


def load_suite(path: str | Path) -> LoadedSuite:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteLoadError(
            [LoadIssue(str(source), None, "file", f"cannot read suite: {exc.strerror}")]
        ) from None
    return load_suite_from_string(text, source=str(source), base_dir=source.parent, path=source)


def load_suite_from_string(
    text: str,
    *,
    source: str = "<string>",
    base_dir: Path | None = None,
    path: Path | None = None,
) -> LoadedSuite:
    root, data = _parse_yaml(text, source)
    return _validate(data, root=root, source=source, base_dir=base_dir, path=path)


def load_suite_from_dict(data: dict[str, Any], *, base_dir: Path | None = None) -> LoadedSuite:
    return _validate(data, root=None, source=None, base_dir=base_dir, path=None)


# --------------------------------------------------------------------------- YAML parsing


def _parse_yaml(text: str, source: str) -> tuple[yaml.Node, dict[str, Any]]:
    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if root is None:
            raise SuiteLoadError([LoadIssue(source, None, "file", "suite file is empty")])
        issues: list[LoadIssue] = []
        _interpolate_env(root, source, issues)
        if issues:
            raise SuiteLoadError(issues)
        data = loader.construct_document(root)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark or exc.context_mark
        line = mark.line + 1 if mark else None
        message = " ".join(part for part in (exc.context, exc.problem) if part) or str(exc)
        raise SuiteLoadError([LoadIssue(source, line, "yaml", message)]) from None
    except yaml.YAMLError as exc:
        raise SuiteLoadError([LoadIssue(source, None, "yaml", str(exc))]) from None
    finally:
        loader.dispose()

    if not isinstance(data, dict):
        raise SuiteLoadError(
            [LoadIssue(source, root.start_mark.line + 1, "file", "suite must be a YAML mapping")]
        )
    return root, data


def _interpolate_env(node: yaml.Node, source: str, issues: list[LoadIssue]) -> None:
    if isinstance(node, yaml.ScalarNode):
        if node.tag == _STR_TAG and "${" in node.value:
            node.value = _substitute(node, source, issues)
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            _interpolate_env(child, source, issues)
    elif isinstance(node, yaml.MappingNode):
        for _key, value in node.value:
            _interpolate_env(value, source, issues)


def _substitute(node: yaml.ScalarNode, source: str, issues: list[LoadIssue]) -> str:
    def replace(match: re.Match[str]) -> str:
        if match.group(0) == "$${":
            return "${"
        name, default = match.group(1), match.group(2)
        value = os.environ.get(name)
        if value is None or (value == "" and default is not None):
            if default is not None:
                return default
            issues.append(
                LoadIssue(
                    source,
                    node.start_mark.line + 1,
                    "env",
                    f"environment variable {name} is not set "
                    f"(use ${{{name}:-default}} to provide a fallback)",
                )
            )
            return ""
        return value

    return _ENV_PATTERN.sub(replace, node.value)


# --------------------------------------------------------------------------- validation


def _validate(
    data: dict[str, Any],
    *,
    root: yaml.Node | None,
    source: str | None,
    base_dir: Path | None,
    path: Path | None,
) -> LoadedSuite:
    issues: list[LoadIssue] = []
    data = dict(data)

    def issue(loc: Loc, message: str) -> None:
        issues.append(
            LoadIssue(
                file=source,
                line=_line_for(root, loc),
                location=_format_loc(loc),
                message=message,
                case_id=_case_id_for(data, loc),
            )
        )

    _import_plugins(data.get("plugins"), base_dir, issue)
    default_registry.load_entry_points()
    _check_duplicate_ids(data, issue)

    # Build assertions ourselves so errors keep their full location.
    reported_prefixes: list[Loc] = []
    cases = data.get("cases")
    if isinstance(cases, list):
        new_cases: list[Any] = []
        for ci, case in enumerate(cases):
            if isinstance(case, dict) and isinstance(case.get("assertions"), list):
                case = dict(case)
                built: list[Any] = []
                for ai, raw in enumerate(case["assertions"]):
                    prefix: Loc = ("cases", ci, "assertions", ai)
                    if not isinstance(raw, dict):
                        built.append(raw)
                        continue
                    try:
                        built.append(default_registry.build(raw))
                    except UnknownAssertionTypeError as exc:
                        issue((*prefix, "type"), str(exc))
                        reported_prefixes.append(prefix[:3])
                        built.append(raw)
                    except ValidationError as exc:
                        for err in exc.errors():
                            issue((*prefix, *_clean_loc(err["loc"])), _clean_msg(err["msg"]))
                        reported_prefixes.append(prefix[:3])
                        built.append(raw)
                case["assertions"] = built
            new_cases.append(case)
        data["cases"] = new_cases

    suite: Suite | None = None
    try:
        suite = Suite.model_validate(data)
    except ValidationError as exc:
        for err in exc.errors():
            loc = _clean_loc(err["loc"])
            if any(loc[: len(p)] == p for p in reported_prefixes):
                continue
            message = _clean_msg(err["msg"])
            if loc == () and "duplicate case ids" in message and issues:
                continue  # already reported per case with line numbers
            issue(loc, message)

    if issues or suite is None:
        raise SuiteLoadError(issues)
    return LoadedSuite(suite=suite, path=path, case_lines=_case_lines(root))


def _clean_loc(loc: Iterable[int | str]) -> Loc:
    # Pydantic inserts union tags (e.g. 'http') into locations; they are not YAML keys.
    out: list[int | str] = []
    for part in loc:
        if part in ("callable", "http") and out and out[-1] == "target":
            continue
        out.append(part)
    return tuple(out)


def _clean_msg(message: str) -> str:
    prefix = "Value error, "
    return message[len(prefix) :] if message.startswith(prefix) else message


def _format_loc(loc: Loc) -> str:
    if not loc:
        return "suite"
    text = ""
    for part in loc:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else str(part)
    return text


def _case_id_for(data: dict[str, Any], loc: Loc) -> str | None:
    if len(loc) >= 2 and loc[0] == "cases" and isinstance(loc[1], int):
        cases = data.get("cases")
        if isinstance(cases, list) and 0 <= loc[1] < len(cases):
            case = cases[loc[1]]
            if isinstance(case, dict) and isinstance(case.get("id"), str):
                return str(case["id"])
    return None


def _check_duplicate_ids(data: dict[str, Any], issue: Any) -> None:
    cases = data.get("cases")
    if not isinstance(cases, list):
        return
    first_seen: dict[str, int] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            continue
        case_id = case["id"]
        if case_id in first_seen:
            issue(
                ("cases", index, "id"),
                f"duplicate case id {case_id!r} (first used by cases[{first_seen[case_id]}])",
            )
        else:
            first_seen[case_id] = index


def _import_plugins(plugins: Any, base_dir: Path | None, issue: Any) -> None:
    if not plugins:
        return
    if not isinstance(plugins, list) or not all(isinstance(p, str) for p in plugins):
        return  # schema validation reports the type error
    ensure_import_paths([Path.cwd(), *([base_dir] if base_dir else [])])
    for index, module_name in enumerate(plugins):
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # report any import-time failure against the suite
            issue(("plugins", index), f"cannot import plugin {module_name!r}: {exc}")


def ensure_import_paths(paths: Sequence[Path]) -> None:
    """Make ``paths`` importable, earlier paths taking priority."""
    for candidate in reversed(paths):
        resolved = str(candidate.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


# --------------------------------------------------------------------------- line lookup


def _line_for(root: yaml.Node | None, loc: Loc) -> int | None:
    if root is None:
        return None
    node: yaml.Node = root
    line = root.start_mark.line + 1
    for part in loc:
        if isinstance(node, yaml.MappingNode) and isinstance(part, str):
            for key_node, value_node in node.value:
                if getattr(key_node, "value", None) == part:
                    line = key_node.start_mark.line + 1
                    node = value_node
                    break
            else:
                break  # missing key: report the parent mapping
        elif isinstance(node, yaml.SequenceNode) and isinstance(part, int):
            if 0 <= part < len(node.value):
                node = node.value[part]
                line = node.start_mark.line + 1
            else:
                break
        else:
            continue
    return line


def _case_lines(root: yaml.Node | None) -> dict[str, int]:
    lines: dict[str, int] = {}
    if not isinstance(root, yaml.MappingNode):
        return lines
    for key_node, value_node in root.value:
        if getattr(key_node, "value", None) != "cases" or not isinstance(
            value_node, yaml.SequenceNode
        ):
            continue
        for item in value_node.value:
            if not isinstance(item, yaml.MappingNode):
                continue
            for k, v in item.value:
                if getattr(k, "value", None) == "id" and isinstance(v, yaml.ScalarNode):
                    lines[v.value] = item.start_mark.line + 1
    return lines
