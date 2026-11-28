"""D6 evaluation cache (benchmark stand-in): key components, window assembly, cutoff guard, multi-process."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp

import numpy as np
import pytest

from shpe_research.calibration.standin.cache import (
    CacheContext,
    ChunkKey,
    ChunkValue,
    CutoffViolation,
    EvalCache,
    account_hash,
)
from shpe_research.trade.account_types import AccountConfig

CTX = CacheContext("data1", "uni1", "exec1", account_hash(AccountConfig()), "code1")


def chunk(i: int) -> ChunkKey:
    start = np.datetime64("2024-01-01") + 7 * i
    days = [str(start + d) for d in range(5)]
    return ChunkKey(days[0], tuple(days))


def val(i: int, n: int = 5) -> ChunkValue:
    return ChunkValue(np.arange(n, dtype=np.float64) * 1e-3 + i, trades=i, rejections=1, ambiguous=2, unresolved=3)


def test_roundtrip_and_window_assembly(tmp_path):
    c = EvalCache(tmp_path)
    c.put_many([(CTX, "cfg", chunk(i), val(i)) for i in range(3)])
    r, missing = c.get_window(CTX, "cfg", [chunk(0), chunk(1), chunk(2)], cutoff="2025-01-01")
    assert missing == [] and r is not None and r.dtype == np.float64 and len(r) == 15
    assert np.array_equal(r[5:10], val(1).returns)
    assert c.get(CTX, "cfg", chunk(2)).trades == 2
    assert c.window_counters(CTX, "cfg", [chunk(0), chunk(1)])["rejections"] == 2


def test_weight_only_change_hits(tmp_path):
    """Weights are not in the key: the same entries serve any policy (the key has no weight field)."""
    c = EvalCache(tmp_path)
    c.put(CTX, "cfg", chunk(0), val(0))
    r, _ = c.get_window(CTX, "cfg", [chunk(0)], "2025-01-01")
    for w in (np.full(5, 0.2), np.array([5, 4, 3, 2, 1]) / 15):  # two policies reuse r
        assert float(np.sum(w * r)) == pytest.approx(float(np.sum(w * val(0).returns)))
    assert c.misses == 0 and c.hits == 1
    assert not any("weight" in f.name for f in dataclasses.fields(CacheContext))


@pytest.mark.parametrize("field", ["data_version", "universe_version", "execution_model", "account_settings",
                                   "code_version"])
def test_miss_for_each_context_component(tmp_path, field):
    c = EvalCache(tmp_path)
    c.put(CTX, "cfg", chunk(0), val(0))
    assert c.get(CTX, "cfg", chunk(0)) is not None
    assert c.get(dataclasses.replace(CTX, **{field: "other"}), "cfg", chunk(0)) is None


def test_miss_for_config_chunk_and_sessions(tmp_path):
    c = EvalCache(tmp_path)
    c.put(CTX, "cfg", chunk(0), val(0))
    assert c.get(CTX, "cfg2", chunk(0)) is None
    assert c.get(CTX, "cfg", chunk(1)) is None
    ch = chunk(0)
    assert c.get(CTX, "cfg", ChunkKey(ch.week_start, ch.sessions[:4])) is None  # same start, different sessions


def test_account_hash_changes_with_settings():
    assert account_hash(AccountConfig()) == account_hash(AccountConfig())
    assert account_hash(AccountConfig()) != account_hash(AccountConfig(cost_bps=11.0))


def test_extending_window_by_one_week_computes_one_chunk_per_config(tmp_path):
    c = EvalCache(tmp_path)
    cfgs = ["a", "b", "c"]
    window = [chunk(i) for i in range(4)]
    for cid in cfgs:
        r, miss = c.get_window(CTX, cid, window, "2025-01-01")
        assert r is None and len(miss) == 4
        c.put_many([(CTX, cid, m, val(0)) for m in miss])
    c.reset_counters()
    window2 = window[1:] + [chunk(4)]  # slide one week
    for cid in cfgs:
        r, miss = c.get_window(CTX, cid, window2, "2025-01-01")
        assert len(miss) == 1 and miss[0] == chunk(4)
        c.put_many([(CTX, cid, m, val(4)) for m in miss])
    s = c.stats()
    assert s["new_chunks"] == 3 and s["new_chunks_per_call"] == [1, 1, 1]
    assert s["hits"] == 9 and s["misses"] == 3 and s["hit_rate"] == 0.75 and s["entries"] == 15


def test_cutoff_guard(tmp_path):
    c = EvalCache(tmp_path)
    c.put(CTX, "cfg", chunk(0), val(0))
    ch = chunk(0)  # ends 2024-01-05
    with pytest.raises(CutoffViolation):
        c.get_window(CTX, "cfg", [ch], cutoff=ch.end)  # end == cutoff
    with pytest.raises(CutoffViolation):
        c.get_window(CTX, "cfg", [ch], cutoff="2024-01-02")
    r, _ = c.get_window(CTX, "cfg", [ch], cutoff="2024-01-06")
    assert r is not None


def test_bad_length_rejected(tmp_path):
    with pytest.raises(ValueError):
        EvalCache(tmp_path).put(CTX, "cfg", chunk(0), val(0, n=3))


def _writer(root: str, n: int) -> int:
    c = EvalCache(root)
    new = 0
    for i in range(n):  # overlapping keys across writers; first writer wins
        new += c.put_many([(CTX, f"cfg{j}", chunk(i), val(i)) for j in range(3)])
    c.close()
    return new


def test_two_processes_write_concurrently(tmp_path):
    n = 40
    with mp.get_context("spawn").Pool(2) as pool:
        news = pool.starmap(_writer, [(str(tmp_path), n), (str(tmp_path), n)])
    c = EvalCache(tmp_path)
    assert sum(news) == c.entries() == 3 * n  # every key inserted exactly once across both writers
    for j in range(3):
        r, miss = c.get_window(CTX, f"cfg{j}", [chunk(i) for i in range(n)], "2030-01-01")
        assert not miss and r is not None
        assert np.array_equal(r[:5], val(0).returns) and np.array_equal(r[-5:], val(n - 1).returns)
    assert c._conn().execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_survives_reopen(tmp_path):
    c = EvalCache(tmp_path)
    c.put(CTX, "cfg", chunk(0), val(0))
    c.close()
    c2 = EvalCache(tmp_path)
    assert c2.entries() == 1 and np.array_equal(c2.get(CTX, "cfg", chunk(0)).returns, val(0).returns)
