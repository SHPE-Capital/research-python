"""D6b: mask-hash deduplication, return-path key fields, per-session granularity, cutoff guard."""

from __future__ import annotations

import numpy as np
import pytest

from shpe_research.calibration.standin.cache import (
    ChunkKey,
    ChunkValue,
    CutoffViolation,
    EvalCache,
    MaskedConfig,
    PathContext,
    account_hash,
    session_bounds,
)
from shpe_research.calibration.standin.keys import ReturnPathKey
from shpe_research.trade.account_types import AccountConfig

CTX = PathContext("data1", "uni1", "exec1", account_hash(AccountConfig()), "code1", 20)
CHUNK = ChunkKey("2024-01-01", tuple(f"2024-01-0{d}" for d in range(1, 6)))
COLS = 4  # minutes per session
SESS = np.repeat(np.arange(5), COLS)
BOUNDS = session_bounds(SESS)
CUT = "2025-01-01"


def mask(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((3, 5 * COLS)) < 0.3


class Replayer:
    """Deterministic fake replay: a pure function of the config's mask slice (as a real replay would be)."""

    def __init__(self, masks: dict[str, np.ndarray]):
        self.masks, self.calls = masks, []

    def __call__(self, cid: str, lo: int, hi: int) -> ChunkValue:
        self.calls.append((cid, lo, hi))
        m = self.masks[cid]
        r = np.array([m[:, s * COLS:(s + 1) * COLS].sum() * 1e-4 for s in range(lo, hi)])
        return ChunkValue(r, trades=int(m[:, lo * COLS:hi * COLS].sum()))


def cfgs(masks: dict[str, np.ndarray], atr: str = "atr1") -> list[MaskedConfig]:
    return [MaskedConfig(k, v, atr) for k, v in masks.items()]


def test_identical_masks_replay_once_and_return_identical_bytes(tmp_path):
    m = mask(1)
    masks = {"a": m, "b": m.copy(), "c": mask(2)}
    c, rp = EvalCache(tmp_path), Replayer(masks)
    out = c.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp, CUT)
    assert sorted(x[0] for x in rp.calls) == ["a", "c"]  # b aliased to a
    assert out["a"].returns.tobytes() == out["b"].returns.tobytes()
    s = c.dedupe_stats()
    assert (s["units"], s["replayed"], s["aliased"], s["store_hits"]) == (3, 2, 1, 0)
    assert s["dedupe_rate"] == pytest.approx(1 / 3, abs=1e-4) and s["path_entries"] == 2
    audit = {r[0]: r[2] for r in c.alias_table()}
    assert audit["a"] == audit["b"] != audit["c"]
    # second call: everything from the store, no replay, bytes equal to recomputed values
    rp2 = Replayer(masks)
    out2 = c.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp2, CUT)
    assert rp2.calls == [] and c.dedupe_stats()["store_hits"] == 2
    fresh = Replayer(masks)
    for k in masks:
        assert out2[k].returns.tobytes() == fresh(k, 0, 5).returns.tobytes() == out[k].returns.tobytes()
        assert out2[k].trades == out[k].trades
    assert c.path_counters["bytes_written"] == 2 * 5 * 8 and c.path_counters["bytes_read"] > 0


@pytest.mark.parametrize("change", ["data_version", "universe_version", "execution_model", "account_hash",
                                    "code_version", "warmup_sessions"])
def test_context_field_changes_miss(tmp_path, change):
    masks = {"a": mask(1)}
    c = EvalCache(tmp_path)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks), Replayer(masks), CUT)
    new = {**CTX.__dict__, change: 21 if change == "warmup_sessions" else "other"}
    rp = Replayer(masks)
    c.evaluate_chunk(PathContext(**new), CHUNK, cfgs(masks), rp, CUT)
    assert len(rp.calls) == 1


def test_changed_account_setting_misses(tmp_path):
    masks = {"a": mask(1)}
    c = EvalCache(tmp_path)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks), Replayer(masks), CUT)
    other = PathContext("data1", "uni1", "exec1", account_hash(AccountConfig(cost_bps=11.0)), "code1", 20)
    rp = Replayer(masks)
    c.evaluate_chunk(other, CHUNK, cfgs(masks), rp, CUT)
    assert len(rp.calls) == 1


def test_changed_atr_misses_even_with_same_mask(tmp_path):
    masks = {"a": mask(1)}
    c = EvalCache(tmp_path)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks, "atrA"), Replayer(masks), CUT)
    rp = Replayer(masks)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks, "atrB"), rp, CUT)
    assert len(rp.calls) == 1
    rp = Replayer(masks)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks, "atrA"), rp, CUT)
    assert rp.calls == []


def test_different_chunk_misses_and_return_path_key_fields_all_matter():
    base = ReturnPathKey("d", "u", "e", "a", "c", 20, "ch", "mh")
    ids = {base.id}
    for f, v in [("data_version", "x"), ("universe_version", "x"), ("execution_model", "x"), ("account_hash", "x"),
                 ("code_version", "x"), ("warmup_sessions", 21), ("chunk_id", "x"), ("mask_hash", "x")]:
        ids.add(ReturnPathKey(**{**base.fields(), f: v}).id)
    assert len(ids) == 9
    assert not any("weight" in k for k in base.fields())


def test_cutoff_guard_still_raises(tmp_path):
    masks = {"a": mask(1)}
    c, rp = EvalCache(tmp_path), Replayer(masks)
    c.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp, CUT)
    for cutoff in (CHUNK.end, "2024-01-02"):
        with pytest.raises(CutoffViolation):
            c.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp, cutoff)
    assert len(rp.calls) == 1  # the violating calls neither read nor replayed


def test_per_session_granularity_shares_flat_days(tmp_path):
    base = mask(1)
    other = base.copy()
    other[:, 2 * COLS:3 * COLS] ^= True  # differs from base on session 2 only
    masks = {"a": base, "b": other}
    c, rp = EvalCache(tmp_path, granularity="session"), Replayer(masks)
    out = c.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp, CUT, session_cols=BOUNDS)
    assert len(rp.calls) == 6  # 5 sessions of a + the one differing session of b
    chunk_level = Replayer(masks)
    for k in masks:  # same returns as a whole-chunk replay
        assert out[k].returns.tobytes() == chunk_level(k, 0, 5).returns.tobytes()
        assert out[k].trades == chunk_level(k, 0, 5).trades
    # default granularity would have replayed both whole chunks
    d, rp2 = EvalCache(tmp_path / "chunk"), Replayer(masks)
    d.evaluate_chunk(CTX, CHUNK, cfgs(masks), rp2, CUT)
    assert len(rp2.calls) == 2


def test_switch_validation(tmp_path):
    assert EvalCache(tmp_path).granularity == "chunk"
    with pytest.raises(ValueError):
        EvalCache(tmp_path, granularity="minute")
    masks = {"a": mask(1)}
    with pytest.raises(ValueError):
        EvalCache(tmp_path, granularity="session").evaluate_chunk(CTX, CHUNK, cfgs(masks), Replayer(masks), CUT)


def test_bad_replay_length_rejected_and_nothing_stored(tmp_path):
    masks = {"a": mask(1)}
    c = EvalCache(tmp_path)
    with pytest.raises(ValueError):
        c.evaluate_chunk(CTX, CHUNK, cfgs(masks), lambda cid, lo, hi: ChunkValue(np.zeros(2)), CUT)
    assert c.dedupe_stats()["path_entries"] == 0
