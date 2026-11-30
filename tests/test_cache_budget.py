from __future__ import annotations

from pathlib import Path

import pytest

from llm_agent_eval_kit.budget import BudgetGuard
from llm_agent_eval_kit.cache import CacheMode, JudgeCache, cache_key
from llm_agent_eval_kit.judges.base import JudgeRequest, JudgeVerdict

IDENTITY = {"model": "openai/x", "prompt_version": "rubric-v1", "temperature": 0.0}
REQUEST = JudgeRequest(rubric="r", input="i", output="o", expected=None)
VERDICT = JudgeVerdict(
    score=0.75,
    raw_score=4,
    reasoning="ok",
    model="openai/x",
    prompt_version="rubric-v1",
    prompt_tokens=10,
    completion_tokens=5,
    cost_usd=0.001,
)


def test_cache_key_is_stable_and_sensitive() -> None:
    key = cache_key(IDENTITY, REQUEST)
    assert key == cache_key(dict(reversed(list(IDENTITY.items()))), REQUEST)
    assert len(key) == 64
    variants = [
        cache_key({**IDENTITY, "model": "openai/y"}, REQUEST),
        cache_key({**IDENTITY, "prompt_version": "rubric-v2"}, REQUEST),
        cache_key(IDENTITY, JudgeRequest(rubric="r2", input="i", output="o")),
        cache_key(IDENTITY, JudgeRequest(rubric="r", input="i", output="o2")),
        cache_key(IDENTITY, JudgeRequest(rubric="r", input="i", output="o", expected="e")),
    ]
    assert key not in variants
    assert len(set(variants)) == len(variants)


def test_read_write_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "c" / "judge.sqlite3"
    key = cache_key(IDENTITY, REQUEST)
    with JudgeCache(path) as cache:
        assert cache.get(key) is None
        cache.put(key, VERDICT)
        hit = cache.get(key)
    assert hit is not None
    assert hit.cached is True
    assert (hit.score, hit.reasoning, hit.cost_usd) == (0.75, "ok", 0.001)
    with JudgeCache(path) as cache:
        stats = cache.stats()
        assert stats["entries"] == 1
        assert stats["models"] == {"openai/x": 1}
        assert cache.clear() == 1
        assert cache.get(key) is None


def test_replay_only_never_writes(tmp_path: Path) -> None:
    path = tmp_path / "judge.sqlite3"
    with JudgeCache(path, CacheMode.REPLAY_ONLY) as cache:
        assert cache.get("k") is None
        cache.put("k", VERDICT)
    assert not path.exists()  # replay-only does not create a cache
    with JudgeCache(path) as cache:
        cache.put("k", VERDICT)
    with JudgeCache(path, CacheMode.REPLAY_ONLY) as cache:
        cache.put("k2", VERDICT)
        assert cache.get("k") is not None
        assert cache.get("k2") is None


def test_off_mode(tmp_path: Path) -> None:
    path = tmp_path / "judge.sqlite3"
    with JudgeCache(path, CacheMode.OFF) as cache:
        cache.put("k", VERDICT)
        assert cache.get("k") is None
        assert not cache.enabled
    assert not path.exists()


def test_budget_call_limit() -> None:
    guard = BudgetGuard(max_calls=2)
    assert guard.try_acquire()
    assert guard.try_acquire()
    assert not guard.try_acquire()
    assert guard.exhausted
    assert guard.exhausted_reason == "max judge calls (2) reached"
    assert guard.calls == 2


def test_budget_cost_limit() -> None:
    guard = BudgetGuard(max_cost_usd=0.01)
    assert guard.try_acquire()
    guard.record_cost(0.006)
    assert guard.try_acquire()
    guard.record_cost(0.006)
    assert not guard.try_acquire()
    assert "max estimated cost" in (guard.exhausted_reason or "")


def test_budget_unlimited_and_validation() -> None:
    guard = BudgetGuard()
    assert all(guard.try_acquire() for _ in range(100))
    assert not guard.exhausted
    with pytest.raises(ValueError, match="max_calls must be >= 0"):
        BudgetGuard(max_calls=-1)
