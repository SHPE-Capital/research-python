"""B7: persisted indicator store: byte-identical reuse, zero recompute on a second run, key changes force a
rebuild, tamper test, process-pool cold builds, and a shared mapped copy across processes."""

from __future__ import annotations

import functools
import hashlib
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest

from shpe_research.calibration.standin.keys import ChunkKeys
from shpe_research.data.calendar import get_calendar
from shpe_research.data.panel import generate_synthetic_panel, open_panel_chunk
from shpe_research.features.momentum import wilder
from shpe_research.strategies.momentum.breakout import indicator_cache as ic_mod
from shpe_research.strategies.momentum.breakout.grid import enumerate_configs
from shpe_research.strategies.momentum.breakout.indicator_cache import IndicatorCache
from shpe_research.strategies.momentum.breakout.indicator_store import (
    PersistedIndicatorCache,
    build_chunks_parallel,
    warm_cache,
)
from shpe_research.strategies.momentum.breakout.signals import signal_mask

WARMUP = 5
LAYERS = ("indicator", "signal")


def _configs():
    out, seen = [], set()
    for c in enumerate_configs():
        if len(c.subset) >= 3 and c.subset not in seen:
            seen.add(c.subset)
            out.append(c)
        if len(out) == 3:
            return out
    raise AssertionError("grid too small")


CONFIGS = _configs()


@pytest.fixture()
def chunks(tmp_path) -> list[Path]:
    sessions = get_calendar().sessions("2024-03-04", "2024-03-15")  # two weeks
    return generate_synthetic_panel(tmp_path / "panel", 6, sessions, seed=3)


def make_cache(dirs, universe="u1", warmup=WARMUP, upto=None) -> PersistedIndicatorCache:
    use = dirs[:upto] if upto else dirs
    keys = ChunkKeys.from_chunk_dirs(use, universe, warmup)
    return PersistedIndicatorCache(open_panel_chunk(use[-1]), use[-1], keys)


def loader(dirs: list[str], index: int):
    d = Path(dirs[index])
    keys = ChunkKeys.from_chunk_dirs([d], "u1", WARMUP)
    return open_panel_chunk(d), d, keys


def masks(cache) -> list[bytes]:
    out = []
    for c in CONFIGS:
        m = signal_mask(cache.panel, c, cache)
        out += [np.ascontiguousarray(m.signal).tobytes(), np.ascontiguousarray(m.atr).tobytes()]
    return out


def test_reused_output_is_byte_identical_to_recomputed(chunks):
    cold = make_cache(chunks)
    stored = masks(cold)
    reference = masks(IndicatorCache(cold.panel))  # plain in-memory path, no store
    assert stored == reference
    warm = make_cache(chunks)
    assert masks(warm) == reference
    for layer in LAYERS:
        assert cold.stats.layers[layer].misses > 0
        assert warm.stats.layers[layer].misses == 0
        assert warm.stats.layers[layer].hits > 0


def test_second_run_computes_nothing(chunks, monkeypatch):
    masks(make_cache(chunks))

    def boom(*a, **k):
        raise AssertionError("recomputed a stored array")

    for name in ("atr", "adx_di", "preceding_high", "ema", "session_vwap", "rvol_ratio", "readiness_masks",
                 "breakout_signal_from_high", "adx_signal", "ema_trend_signal", "rvol_signal_from_ratio",
                 "vwap_band_signal"):
        monkeypatch.setattr(ic_mod, name, boom)
    warm = make_cache(chunks)
    masks(warm)
    st = warm.stats
    assert sum(s.misses for s in st.layers.values()) == 0
    assert sum(s.bytes_written for s in st.layers.values()) == 0
    assert all(s.new_chunks == 0 for s in st.layers.values())
    assert all(s.bytes_mapped > 0 for s in st.layers.values())


def test_loaded_arrays_are_read_only_memory_maps(chunks):
    masks(make_cache(chunks))
    warm = make_cache(chunks)
    a = warm.atr14()
    assert isinstance(a, np.memmap) and not a.flags.writeable
    assert not warm.breakout(20, 0.5).flags.writeable
    assert all(not v.flags.writeable for v in warm.adx(14))  # tuple entry
    assert "atr14" in warm.readiness()  # dict entry


def test_counters_new_chunk_and_bytes(chunks):
    cold = make_cache(chunks)
    masks(cold)
    for layer in LAYERS:
        s = cold.stats.layers[layer]
        assert s.new_chunks == 1
        assert s.bytes_written > 0
    on_disk = sum(p.stat().st_size for p in (chunks[-1] / "store").rglob("*.npy"))
    assert on_disk == sum(s.bytes_written for s in cold.stats.layers.values())
    other = make_cache(chunks, upto=1)  # a different chunk: its own new chunk
    masks(other)
    assert other.stats.layers["indicator"].new_chunks == 1


@pytest.mark.parametrize("change", ["universe", "warmup"])
def test_changed_key_component_forces_rebuild(chunks, change):
    masks(make_cache(chunks))
    other = make_cache(chunks, universe="u2") if change == "universe" else make_cache(chunks, warmup=WARMUP + 1)
    masks(other)
    for layer in LAYERS:
        assert other.stats.layers[layer].hits == 0
        assert other.stats.layers[layer].misses > 0


def test_changed_code_version_forces_rebuild(chunks):
    masks(make_cache(chunks))
    cache = make_cache(chunks)
    cache.keys = ChunkKeys(cache.keys.panel, WARMUP, "other-code", cache.keys.readiness_version)
    masks(cache)
    assert cache.stats.layers["indicator"].hits == 0


def test_numpy_reference_path_is_a_separate_key_and_selectable(chunks, monkeypatch):
    numba_keys = make_cache(chunks).keys
    monkeypatch.setenv(wilder.NUMBA_ENV, "0")
    np_cache = make_cache(chunks)
    assert np_cache.keys.code_version != numba_keys.code_version
    assert np_cache.keys.code_version.endswith("-numpy")
    masks(np_cache)
    assert np_cache.stats.layers["indicator"].hits == 0
    assert masks(np_cache) == masks(IndicatorCache(np_cache.panel))


def test_tamper_one_bar_changes_chunk_id_and_misses_every_layer(chunks):
    masks(make_cache(chunks))
    before = make_cache(chunks)
    close = np.load(chunks[-1] / "close.npy", mmap_mode="r+")
    close[2, 100] *= np.float32(1.01)
    close.flush()
    del close
    after = make_cache(chunks)
    assert after.keys.panel.id != before.keys.panel.id
    masks(after)
    for layer in LAYERS:
        assert after.stats.layers[layer].hits == 0
        assert after.stats.layers[layer].misses > 0


def test_tamper_in_warmup_prefix_chunk_invalidates_later_chunk(chunks):
    masks(make_cache(chunks))  # panel = prefix chunk 0 + chunk 1
    before = make_cache(chunks).keys.panel.id
    vol = np.load(chunks[0] / "volume.npy", mmap_mode="r+")
    vol[0, 0] += np.float32(1)
    vol.flush()
    del vol
    after = make_cache(chunks)
    assert after.keys.panel.id != before
    masks(after)
    assert after.stats.layers["indicator"].hits == 0


def test_lost_write_race_keeps_the_winner_and_leaves_no_temp(chunks):
    a, b = make_cache(chunks), make_cache(chunks)
    expected = np.array(a.atr14())
    path = b.entry_path(("atr", 14))
    assert path.is_dir()  # a already wrote it; b now "loses" the rename
    value = b._write(path, np.zeros_like(expected), "indicator")
    assert np.array_equal(value, expected, equal_nan=True)
    assert not list(path.parent.glob("*.tmp-*"))


def test_process_pool_cold_build_then_all_hits(chunks):
    ld = functools.partial(loader, [str(p) for p in chunks])
    cold = build_chunks_parallel(ld, [0, 1], CONFIGS, workers=2)
    assert all(cold.layers[n].misses > 0 and cold.layers[n].new_chunks == 2 for n in LAYERS)
    warm = build_chunks_parallel(ld, [0, 1], CONFIGS, workers=1)
    assert all(warm.layers[n].misses == 0 and warm.layers[n].hits > 0 for n in LAYERS)
    panel, d, keys = ld(1)  # pool-built entries equal an in-process recompute
    cache = PersistedIndicatorCache(panel, d, keys)
    assert masks(cache) == masks(IndicatorCache(panel))
    assert cache.stats.layers["indicator"].misses == 0


def _digest_worker(dirs: list[str], q) -> None:
    cache = make_cache([Path(d) for d in dirs])
    a = cache.atr14()
    q.put((isinstance(a, np.memmap), hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
           cache.stats.layers["indicator"].hits, cache.stats.layers["indicator"].misses))


def test_two_processes_share_one_stored_copy(chunks):
    ref = make_cache(chunks)
    expected = hashlib.sha256(np.ascontiguousarray(ref.atr14()).tobytes()).hexdigest()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_digest_worker, args=([str(p) for p in chunks], q)) for _ in range(2)]
    for p in procs:
        p.start()
    results = [q.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(30)
    assert all(r == (True, expected, 1, 0) for r in results)
    assert len(list((chunks[-1] / "store").glob("atr-*"))) == 1


def test_unknown_cache_key_is_rejected(chunks):
    cache = make_cache(chunks)
    with pytest.raises(KeyError):
        cache._get(("mystery", 1), lambda: np.zeros(1))


def test_warm_cache_populates_signals(chunks):
    cache = make_cache(chunks)
    warm_cache(cache, CONFIGS)
    assert cache.stats.layers["signal"].misses > 0
