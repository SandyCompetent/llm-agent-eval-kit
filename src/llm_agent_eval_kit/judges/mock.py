"""A deterministic, key-free stand-in judge for tests, demos and CI.

It is *not* a quality signal. Models:

* ``mock`` - keyword overlap between the case ``expected`` text and the output
* ``mock/pass`` - always scores 5
* ``mock/fail`` - always scores 1
"""

from __future__ import annotations

import re
from typing import Any

from llm_agent_eval_kit.errors import ConfigError
from llm_agent_eval_kit.judges.base import JudgeRequest, JudgeVerdict, normalise

_WORD = re.compile(r"[a-z0-9]+")
# fmt: off
_STOPWORDS = frozenset((
    "about", "after", "also", "because", "been", "before", "being", "could", "from",
    "have", "into", "just", "more", "most", "only", "other", "over", "same", "should",
    "some", "such", "than", "that", "their", "them", "then", "there", "these", "they",
    "this", "very", "what", "when", "where", "which", "while", "will", "with", "would",
    "your",
))
# fmt: on


def _stem(word: str) -> str:
    """Crude suffix stripping so 'repaired' matches 'repair' and 'items' matches 'item'."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _keywords(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if len(w) > 3 and w not in _STOPWORDS}


class MockJudge:
    cacheable = False
    prompt_version = "mock-v1"

    def __init__(self, model: str = "mock") -> None:
        mode = model.split("/", 1)[1] if "/" in model else "heuristic"
        if mode not in ("heuristic", "pass", "fail"):
            raise ConfigError(f"unknown mock judge {model!r}; use mock, mock/pass or mock/fail")
        self.model = model
        self.mode = mode
        self.warnings: list[str] = []
        self.calls = 0

    def identity(self) -> dict[str, Any]:
        return {"model": self.model, "prompt_version": self.prompt_version}

    async def evaluate(self, request: JudgeRequest) -> JudgeVerdict:
        self.calls += 1
        raw, reasoning = self._score(request)
        return JudgeVerdict(
            score=normalise(raw),
            raw_score=raw,
            reasoning=reasoning,
            model=self.model,
            prompt_version=self.prompt_version,
        )

    def _score(self, request: JudgeRequest) -> tuple[float, str]:
        if self.mode == "pass":
            return 5.0, "mock judge: always passes"
        if self.mode == "fail":
            return 1.0, "mock judge: always fails"
        if not request.output.strip():
            return 1.0, "mock judge: output is empty"
        if not request.expected:
            return 5.0, "mock judge: non-empty output and no reference to compare"
        wanted = _keywords(request.expected)
        if not wanted:
            return 5.0, "mock judge: reference has no keywords to compare"
        found = wanted & _keywords(request.output)
        raw = 1.0 + round(4 * len(found) / len(wanted))
        missing = sorted(wanted - found)[:5]
        detail = f"; missing: {', '.join(missing)}" if missing else ""
        return raw, f"mock judge: {len(found)}/{len(wanted)} reference keywords present{detail}"
