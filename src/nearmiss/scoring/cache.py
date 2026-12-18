"""Scoring cache — cache by episode, not by variant (§7).

Many ladder rungs differ only in prompt or frame budget and share the same
underlying footage, so trajectory generation happens once and scoring reads
from it many times. Built in from the start rather than retrofitted: at ~120k
scoring calls per environment suite there is no margin for many full re-runs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from ..ladder import LadderVariant


def _key(traj_id: str, variant: LadderVariant) -> str:
    payload = json.dumps([traj_id, list(map(str, variant.cache_key_parts))], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class ScoreCache:
    """SQLite-backed, one row per (trajectory, variant-that-matters).

    SQLite rather than a directory of JSON files because the sweep writes from
    array jobs on shared storage, and NFS plus 120k small files is its own
    failure mode. WAL mode, one writer per job, readers unblocked.
    """

    def __init__(self, path: str | Path = "data/cache/scores.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=60.0)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS scores (
                   key TEXT PRIMARY KEY,
                   traj_id TEXT NOT NULL,
                   variant_id TEXT NOT NULL,
                   score REAL NOT NULL,
                   raw TEXT,
                   meta TEXT
               )"""
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_variant ON scores(variant_id)")
        self.conn.commit()

    def get(self, traj_id: str, variant: LadderVariant) -> float | None:
        row = self.conn.execute("SELECT score FROM scores WHERE key=?", (_key(traj_id, variant),)).fetchone()
        return None if row is None else float(row[0])

    def put(self, traj_id: str, variant: LadderVariant, score: float, raw: Any = None, meta: dict | None = None):
        self.conn.execute(
            "INSERT OR REPLACE INTO scores (key, traj_id, variant_id, score, raw, meta) VALUES (?,?,?,?,?,?)",
            (
                _key(traj_id, variant),
                traj_id,
                variant.variant_id,
                float(score),
                json.dumps(raw),
                json.dumps(meta or {}),
            ),
        )

    def commit(self) -> None:
        self.conn.commit()

    def count(self, variant_id: str | None = None) -> int:
        if variant_id is None:
            return int(self.conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0])
        return int(
            self.conn.execute("SELECT COUNT(*) FROM scores WHERE variant_id=?", (variant_id,)).fetchone()[0]
        )

    def __enter__(self) -> "ScoreCache":
        return self

    def __exit__(self, *exc) -> None:
        self.commit()
        self.conn.close()
