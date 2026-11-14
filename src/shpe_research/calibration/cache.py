"""D6 evaluation cache: exact per-week daily net-return paths per (context, config, week chunk).

Person 1 benchmark stand-in for D6; Person 2 may replace this file; keep the public API.

Storage: one SQLite file in WAL mode, one row per entry with the float64 array as a blob. Picked over Parquet
because several processes can read and write one file safely (SQLite locking + busy timeout), an entry is one
atomic transaction, and there is no per-entry file churn for millions of tiny arrays.

Key = data version, universe schedule version, execution model, account settings hash, code version, config ID,
and the week chunk (week start date + the session dates it covers). Weights are NOT part of the key, so every
weighting policy shares entries. A window is the concatenation of its chunks.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DB_NAME = "d6_eval_cache.sqlite"
_BUSY_TIMEOUT_S = 60.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    key TEXT PRIMARY KEY,
    config_id TEXT NOT NULL,
    week_start TEXT NOT NULL,
    n_sessions INTEGER NOT NULL,
    returns BLOB NOT NULL,
    trades INTEGER NOT NULL,
    rejections INTEGER NOT NULL,
    ambiguous INTEGER NOT NULL,
    unresolved INTEGER NOT NULL
)
"""


class CutoffViolation(ValueError):
    """A chunk ending at or after the selection cutoff was requested (look-ahead)."""


def account_hash(account: Any) -> str:
    """Stable hash of an AccountConfig (any dataclass instance, or a plain mapping)."""
    is_dc = dataclasses.is_dataclass(account) and not isinstance(account, type)
    obj = dataclasses.asdict(account) if is_dc else account
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheContext:
    """The non-config, non-chunk parts of the key."""

    data_version: str
    universe_version: str
    execution_model: str
    account_settings: str  # use ``account_hash(AccountConfig)``
    code_version: str


@dataclass(frozen=True)
class ChunkKey:
    """A week chunk: its start date and the session dates it covers (ISO strings, ascending)."""

    week_start: str
    sessions: tuple[str, ...]

    @property
    def end(self) -> str:
        return self.sessions[-1]


@dataclass(frozen=True)
class ChunkValue:
    returns: np.ndarray  # float64, one value per session in the chunk (zero-trade days included)
    trades: int = 0
    rejections: int = 0
    ambiguous: int = 0
    unresolved: int = 0


def _day(x: str | date | pd.Timestamp) -> date:
    return pd.Timestamp(x).date()


def _entry_key(ctx: CacheContext, config_id: str, chunk: ChunkKey) -> str:
    payload = [ctx.data_version, ctx.universe_version, ctx.execution_model, ctx.account_settings,
               ctx.code_version, config_id, chunk.week_start, list(chunk.sessions)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


class EvalCache:
    """SQLite-WAL backed cache; one connection per thread, safe across processes."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / DB_NAME
        self._local = threading.local()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.new_chunks = 0
        self.new_chunks_per_call: list[int] = []
        self._conn().execute("SELECT 1")

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute(f"PRAGMA busy_timeout={int(_BUSY_TIMEOUT_S * 1000)}")
            c.execute(_SCHEMA)
            self._local.conn = c
        return c

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None

    # ------------------------------------------------------------------ single entries

    def get(self, ctx: CacheContext, config_id: str, chunk: ChunkKey) -> ChunkValue | None:
        row = self._conn().execute(
            "SELECT returns, trades, rejections, ambiguous, unresolved FROM entries WHERE key=?",
            (_entry_key(ctx, config_id, chunk),)).fetchone()
        with self._lock:
            if row is None:
                self.misses += 1
            else:
                self.hits += 1
        if row is None:
            return None
        return ChunkValue(np.frombuffer(row[0], dtype=np.float64).copy(), *map(int, row[1:]))

    def put(self, ctx: CacheContext, config_id: str, chunk: ChunkKey, value: ChunkValue) -> bool:
        """Store one entry; returns True if it was new."""
        return self.put_many([(ctx, config_id, chunk, value)]) == 1

    def put_many(self, items: Iterable[tuple[CacheContext, str, ChunkKey, ChunkValue]]) -> int:
        """Store entries in one transaction; first writer wins (values are deterministic). Returns new count."""
        rows = []
        for ctx, cid, chunk, v in items:
            r = np.ascontiguousarray(v.returns, dtype=np.float64)
            if r.ndim != 1 or len(r) != len(chunk.sessions):
                raise ValueError(f"returns shape {r.shape} != {len(chunk.sessions)} sessions of {chunk.week_start}")
            rows.append((_entry_key(ctx, cid, chunk), cid, chunk.week_start, len(r), r.tobytes(),
                         int(v.trades), int(v.rejections), int(v.ambiguous), int(v.unresolved)))
        conn = self._conn()
        new = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                new += conn.execute("INSERT OR IGNORE INTO entries VALUES (?,?,?,?,?,?,?,?,?)", row).rowcount
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        with self._lock:
            self.new_chunks += new
            self.new_chunks_per_call.append(new)
        return new

    # ------------------------------------------------------------------ windows

    def get_window(self, ctx: CacheContext, config_id: str, chunks: Sequence[ChunkKey],
                   cutoff: str | date | pd.Timestamp) -> tuple[np.ndarray | None, list[ChunkKey]]:
        """(concatenated returns or None, missing chunks). Raises CutoffViolation if a chunk ends at/after cutoff."""
        cut = _day(cutoff)
        for ch in chunks:
            if _day(ch.end) >= cut:
                raise CutoffViolation(f"chunk {ch.week_start} ends {ch.end}, not before cutoff {cut}")
        parts: list[np.ndarray] = []
        missing: list[ChunkKey] = []
        for ch in chunks:
            v = self.get(ctx, config_id, ch)
            if v is None:
                missing.append(ch)
            else:
                parts.append(v.returns)
        if missing:
            return None, missing
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)), []

    def window_counters(self, ctx: CacheContext, config_id: str, chunks: Sequence[ChunkKey]) -> dict[str, int]:
        """Summed trades/rejections/ambiguous/unresolved over the cached chunks of a window (no hit counting)."""
        tot = {"trades": 0, "rejections": 0, "ambiguous": 0, "unresolved": 0}
        conn = self._conn()
        for ch in chunks:
            row = conn.execute("SELECT trades, rejections, ambiguous, unresolved FROM entries WHERE key=?",
                               (_entry_key(ctx, config_id, ch),)).fetchone()
            if row:
                for k, x in zip(tot, row, strict=True):
                    tot[k] += int(x)
        return tot

    # ------------------------------------------------------------------ counters

    def entries(self) -> int:
        return int(self._conn().execute("SELECT COUNT(*) FROM entries").fetchone()[0])

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "entries": self.entries(), "new_chunks": self.new_chunks,
                "new_chunks_per_call": list(self.new_chunks_per_call)}

    def reset_counters(self) -> None:
        with self._lock:
            self.hits = self.misses = self.new_chunks = 0
            self.new_chunks_per_call = []
