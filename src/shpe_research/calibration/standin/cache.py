"""D6 evaluation cache: exact per-week daily net-return paths per (context, config, week chunk).

Person 1 benchmark stand-in for D6; Person 2 may replace this file; keep the public API.

Storage: one SQLite file in WAL mode, one row per entry with the float64 array as a blob. Picked over Parquet
because several processes can read and write one file safely (SQLite locking + busy timeout), an entry is one
atomic transaction, and there is no per-entry file churn for millions of tiny arrays.

Key = data version, universe schedule version, execution model, account settings hash, code version, config ID,
and the week chunk (week start date + the session dates it covers). Weights are NOT part of the key, so every
weighting policy shares entries. A window is the concatenation of its chunks.

D6b adds mask-hash deduplication (``EvalCache.evaluate_chunk``): the final mask hash (mask + ATR key) is computed per
(config, chunk) before replay, return paths are stored under ``ReturnPathKey`` (context incl. warm-up length + chunk
+ mask hash), only unseen keys are replayed, and a ``config_id`` -> ``mask_hash`` alias table is kept for audit.
``granularity="session"`` keys per session instead of per chunk (positions are flat every night).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shpe_research.calibration.standin.keys import ReturnPathKey, mask_hash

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

_PATH_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS paths (
    key TEXT PRIMARY KEY, mask_hash TEXT NOT NULL, chunk_id TEXT NOT NULL, n_sessions INTEGER NOT NULL,
    returns BLOB NOT NULL, trades INTEGER NOT NULL, rejections INTEGER NOT NULL,
    ambiguous INTEGER NOT NULL, unresolved INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS aliases (
    alias_key TEXT PRIMARY KEY, config_id TEXT NOT NULL, chunk_id TEXT NOT NULL, mask_hash TEXT NOT NULL,
    path_key TEXT NOT NULL)""",
)
GRANULARITIES = ("chunk", "session")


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
class PathContext:
    """D6b return-path context: the shared parts of every ``ReturnPathKey`` (warm-up length is part of the key)."""

    data_version: str
    universe_version: str
    execution_model: str
    account_hash: str
    code_version: str
    warmup_sessions: int


@dataclass(frozen=True)
class MaskedConfig:
    """One config's final entry mask (bool, symbol x minute) and the key of the ATR array that sizes/exits it."""

    config_id: str
    signal: np.ndarray
    atr_key: str


def session_bounds(session_index: np.ndarray) -> np.ndarray:
    """Column offsets ``[0, ..., n_columns]`` of each session in a (non-decreasing) ``session_index``."""
    si = np.asarray(session_index)
    return np.concatenate([[0], np.flatnonzero(np.diff(si)) + 1, [len(si)]]).astype(np.int64)


# replay(config_id, first_session, end_session) -> ChunkValue covering sessions[first:end] of the chunk
ReplayFn = Callable[[str, int, int], "ChunkValue"]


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

    def __init__(self, root: str | Path, granularity: str = "chunk") -> None:
        if granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
        self.granularity = granularity
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / DB_NAME
        self._local = threading.local()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.new_chunks = 0
        self.new_chunks_per_call: list[int] = []
        self._reset_path_counters()
        self._conn().execute("SELECT 1")

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute(f"PRAGMA busy_timeout={int(_BUSY_TIMEOUT_S * 1000)}")
            c.execute(_SCHEMA)
            for ddl in _PATH_SCHEMA:
                c.execute(ddl)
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

    # ------------------------------------------------------------------ D6b mask-hash deduplication

    def _reset_path_counters(self) -> None:
        self.path_counters = {"hits": 0, "misses": 0, "new": 0, "bytes_read": 0, "bytes_written": 0}
        self.dedupe = {"units": 0, "store_hits": 0, "aliased": 0, "replayed": 0}

    def evaluate_chunk(self, ctx: PathContext, chunk: ChunkKey, configs: Sequence[MaskedConfig],
                       replay: ReplayFn, cutoff: str | date | pd.Timestamp,
                       session_cols: np.ndarray | None = None) -> dict[str, ChunkValue]:
        """Return path per config for one chunk, replaying each unseen (mask hash, context, unit) once.

        Units are the whole chunk (``granularity="chunk"``) or each session (``"session"``; needs ``session_cols``,
        the column offsets from ``session_bounds``). ``mask_hash`` is computed for every (config, unit) before any
        replay; configs whose hash is already stored, or equals an earlier config's in this call, are aliased.
        Raises ``CutoffViolation`` if the chunk ends at/after ``cutoff``.
        """
        cut = _day(cutoff)
        if _day(chunk.end) >= cut:
            raise CutoffViolation(f"chunk {chunk.week_start} ends {chunk.end}, not before cutoff {cut}")
        n_sess = len(chunk.sessions)
        if self.granularity == "session":
            if session_cols is None or len(session_cols) != n_sess + 1:
                raise ValueError("session granularity needs session_cols with len(chunk.sessions) + 1 offsets")
            units = [(f"session:{chunk.sessions[i]}", i, i + 1, int(session_cols[i]), int(session_cols[i + 1]))
                     for i in range(n_sess)]
        else:
            digest = hashlib.sha256(json.dumps([chunk.week_start, list(chunk.sessions)]).encode("utf-8"))
            units = [("chunk:" + digest.hexdigest()[:32], 0, n_sess, 0, -1)]

        plan: list[tuple[str, list[tuple[str, str, str]]]] = []  # config -> [(chunk_id, mask_hash, path key)]
        reps: dict[str, tuple[str, int, int, str, str]] = {}  # path key -> (config_id, lo, hi, mh, chunk_id)
        for cfg in configs:
            row = []
            for chunk_id, lo, hi, c0, c1 in units:
                sig = cfg.signal[:, c0:] if c1 < 0 else cfg.signal[:, c0:c1]
                mh = mask_hash(sig, cfg.atr_key)
                key = ReturnPathKey(ctx.data_version, ctx.universe_version, ctx.execution_model, ctx.account_hash,
                                    ctx.code_version, int(ctx.warmup_sessions), chunk_id, mh).id
                reps.setdefault(key, (cfg.config_id, lo, hi, mh, chunk_id))
                row.append((chunk_id, mh, key))
            plan.append((cfg.config_id, row))

        conn = self._conn()
        found: dict[str, ChunkValue] = {}
        seen: set[str] = set()
        counts = {"units": 0, "store_hits": 0, "aliased": 0, "replayed": 0, "bytes_read": 0, "bytes_written": 0}
        for _, row in plan:
            for _chunk_id, _mh, key in row:
                counts["units"] += 1
                if key in seen:
                    counts["aliased"] += 1
                    continue
                seen.add(key)
                r = conn.execute("SELECT returns, trades, rejections, ambiguous, unresolved FROM paths WHERE key=?",
                                 (key,)).fetchone()
                if r is not None:
                    found[key] = ChunkValue(np.frombuffer(r[0], dtype=np.float64).copy(), *map(int, r[1:]))
                    counts["store_hits"] += 1
                    counts["bytes_read"] += len(r[0])
        new_rows = []
        for key, (cid, lo, hi, mh, chunk_id) in reps.items():
            if key in found:
                continue
            v = replay(cid, lo, hi)
            ret = np.ascontiguousarray(v.returns, dtype=np.float64)
            if ret.ndim != 1 or len(ret) != hi - lo:
                raise ValueError(f"replay returned shape {ret.shape}, expected ({hi - lo},)")
            found[key] = ChunkValue(ret, int(v.trades), int(v.rejections), int(v.ambiguous), int(v.unresolved))
            new_rows.append((key, mh, chunk_id, len(ret), ret.tobytes(), int(v.trades), int(v.rejections),
                             int(v.ambiguous), int(v.unresolved)))
            counts["replayed"] += 1
        alias_rows = []
        for cid, row in plan:
            for chunk_id, mh, key in row:
                akey = hashlib.sha256(json.dumps([dataclasses.asdict(ctx), cid, chunk_id]).encode()).hexdigest()
                alias_rows.append((akey, cid, chunk_id, mh, key))
        new = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for r in new_rows:
                n = conn.execute("INSERT OR IGNORE INTO paths VALUES (?,?,?,?,?,?,?,?,?)", r).rowcount
                new += n
                counts["bytes_written"] += len(r[4]) * n
            conn.executemany("INSERT OR IGNORE INTO aliases VALUES (?,?,?,?,?)", alias_rows)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        with self._lock:
            self.path_counters["hits"] += counts["store_hits"] + counts["aliased"]
            self.path_counters["misses"] += counts["replayed"]
            self.path_counters["new"] += new
            self.path_counters["bytes_read"] += counts["bytes_read"]
            self.path_counters["bytes_written"] += counts["bytes_written"]
            for k in ("units", "store_hits", "aliased", "replayed"):
                self.dedupe[k] += counts[k]

        out: dict[str, ChunkValue] = {}
        for cid, row in plan:
            vals = [found[key] for _, _, key in row]
            out[cid] = ChunkValue(np.concatenate([v.returns for v in vals]), sum(v.trades for v in vals),
                                  sum(v.rejections for v in vals), sum(v.ambiguous for v in vals),
                                  sum(v.unresolved for v in vals))
        return out

    def alias_table(self, config_id: str | None = None) -> list[tuple[str, str, str]]:
        """Audit rows ``(config_id, chunk_id, mask_hash)``, optionally for one config."""
        q = "SELECT config_id, chunk_id, mask_hash FROM aliases"
        rows = self._conn().execute(q + (" WHERE config_id=?" if config_id else "") + " ORDER BY config_id, chunk_id",
                                    (config_id,) if config_id else ()).fetchall()
        return [(a, b, c) for a, b, c in rows]

    def dedupe_stats(self) -> dict[str, Any]:
        """E1 counters for the return-path layer: dedupe rate = units not replayed / units."""
        d = self.dedupe
        return {**d, "dedupe_rate": round(1 - d["replayed"] / d["units"], 4) if d["units"] else 0.0,
                "path_layer": dict(self.path_counters),
                "path_entries": int(self._conn().execute("SELECT COUNT(*) FROM paths").fetchone()[0])}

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
            self._reset_path_counters()
