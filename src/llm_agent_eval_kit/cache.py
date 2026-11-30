"""On-disk cache of judge verdicts (stdlib sqlite3).

A verdict is reused only when the judge settings, prompt version, rubric, input,
reference and agent output are all identical, so a cache hit is always safe.
"""

from __future__ import annotations

import enum
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_agent_eval_kit.judges.base import JudgeRequest, JudgeVerdict

DEFAULT_CACHE_PATH = Path(".llm-agent-eval-cache") / "judge.sqlite3"
CACHE_SCHEMA_VERSION = 1


class CacheMode(str, enum.Enum):
    READ_WRITE = "read-write"
    REPLAY_ONLY = "replay-only"
    OFF = "off"

    def __str__(self) -> str:
        return self.value


def cache_key(judge_identity: dict[str, Any], request: JudgeRequest) -> str:
    payload = {
        "v": CACHE_SCHEMA_VERSION,
        "judge": judge_identity,
        "rubric": request.rubric,
        "input": request.input,
        "expected": request.expected,
        "output": request.output,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class JudgeCache:
    def __init__(
        self, path: str | Path = DEFAULT_CACHE_PATH, mode: CacheMode = CacheMode.READ_WRITE
    ):
        self.path = Path(path)
        self.mode = CacheMode(mode)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if self.mode is CacheMode.OFF:
            return
        if self.mode is CacheMode.REPLAY_ONLY and not self.path.exists():
            return  # nothing recorded yet: every lookup misses, nothing is created
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS verdicts ("
            " key TEXT PRIMARY KEY,"
            " model TEXT NOT NULL,"
            " prompt_version TEXT NOT NULL,"
            " verdict TEXT NOT NULL,"
            " created_at TEXT NOT NULL)"
        )
        self._conn.commit()

    @property
    def enabled(self) -> bool:
        return self.mode is not CacheMode.OFF

    def get(self, key: str) -> JudgeVerdict | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict FROM verdicts WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        verdict = JudgeVerdict.from_dict(json.loads(row[0]))
        verdict.cached = True
        return verdict

    def put(self, key: str, verdict: JudgeVerdict) -> None:
        if self._conn is None or self.mode is not CacheMode.READ_WRITE:
            return
        data = verdict.to_dict()
        data["cached"] = False
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?)",
                (
                    key,
                    verdict.model,
                    verdict.prompt_version,
                    json.dumps(data),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "path": str(self.path),
            "exists": self.path.exists(),
            "entries": 0,
            "size_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "models": {},
            "oldest": None,
            "newest": None,
        }
        if self._conn is None:
            return info
        with self._lock:
            info["entries"] = self._conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
            rows = self._conn.execute(
                "SELECT model, COUNT(*) FROM verdicts GROUP BY model ORDER BY 2 DESC"
            ).fetchall()
            oldest, newest = self._conn.execute(
                "SELECT MIN(created_at), MAX(created_at) FROM verdicts"
            ).fetchone()
        info["models"] = dict(rows)
        info["oldest"], info["newest"] = oldest, newest
        return info

    def clear(self) -> int:
        if self._conn is None:
            return 0
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
            self._conn.execute("DELETE FROM verdicts")
            self._conn.commit()
            self._conn.execute("VACUUM")
        return int(count)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> JudgeCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
