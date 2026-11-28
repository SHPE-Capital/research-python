"""D9: strategy registry and chunk-major scheduler on the synthetic panel (no broker calls, no data pulls)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from shpe_research.calibration.standin.cache import ChunkKey, CutoffViolation, EvalCache
from shpe_research.calibration.standin.keys import ChunkKeys
from shpe_research.calibration.standin.scheduler import (
    ChunkMajorScheduler,
    ChunkRef,
    OpenedChunk,
    RunContext,
)
from shpe_research.calibration.standin.strategies import StrategySpec, load_strategies
from shpe_research.data.calendar import get_calendar
from shpe_research.data.panel import generate_synthetic_panel, open_panel_chunk, read_meta
from shpe_research.strategies.momentum.breakout.grid import GridDomain
from shpe_research.strategies.momentum.breakout.signals import signal_mask
from shpe_research.trade.account_types import AccountConfig

GRID = {
    "version": "t1",
    "components": {"breakout": {"n": [10, 20], "b": [0, 0.1]}, "adx": {"period": [7], "q": [15, 25]}},
    "required": ["breakout"], "min_components": 2, "max_components": 2,
}
CTX = RunContext("data-t", "uni-t", "exec-t", "code-t")
CUT = "2030-01-01"


def spec(sid="s1", budget=100, seed=1, account=None, fn=signal_mask, grid=GRID) -> StrategySpec:
    return StrategySpec(sid, GridDomain.from_mapping(grid), fn, budget, seed, account or {})


class Env:
    """A fresh synthetic panel (the indicator store lives beside it) plus a fresh cache, so runs are isolated."""

    def __init__(self, root: Path) -> None:
        sessions = get_calendar().sessions("2024-03-04", "2024-03-15")  # two week chunks
        self.dirs = generate_synthetic_panel(root / "panel", 6, sessions, seed=3)
        self.root = root
        self.loads: list[int] = []

    def refs(self) -> list[ChunkRef]:
        out = []
        for d in self.dirs:
            meta = read_meta(d)
            keys = ChunkKeys.from_chunk_dirs([d], "uni-t", 0)
            out.append(ChunkRef(keys.panel.id, ChunkKey(meta["sessions"][0], tuple(meta["sessions"])), 0))
        return out

    def load(self, i: int) -> OpenedChunk:
        self.loads.append(i)
        d = self.dirs[i]
        return OpenedChunk(open_panel_chunk(d), d, ChunkKeys.from_chunk_dirs([d], "uni-t", 0))

    def scheduler(self, specs, cache=None, progress=True, loader=None, cutoff=CUT) -> ChunkMajorScheduler:
        return ChunkMajorScheduler(
            specs, AccountConfig(), CTX, self.refs(), loader or self.load, cache or EvalCache(self.root / "cache"),
            cutoff, self.root / "progress" if progress else None)


@pytest.fixture()
def env(tmp_path) -> Env:
    return Env(tmp_path / "e")


def alone(tmp_path, s: StrategySpec, tag: str):
    return Env(tmp_path / tag).scheduler([s]).run()


# --------------------------------------------------------------------------------------- registry
def test_registry_loads_specs_from_config_and_namespaces_ids():
    proto = {"account": {"max_positions": 5},
             "strategies": [{"id": "a", "kind": "breakout", "grid": GRID, "budget": 3, "seed": 9},
                            {"id": "b", "kind": "breakout", "grid": GRID, "budget": 2, "seed": 4,
                             "account": {"exit": {"initial_stop_atr": 3.0}}}]}
    a, b = load_strategies(proto)
    assert (a.namespace, b.namespace) == ("a:t1", "b:t1")
    assert (a.budget, a.seed, b.budget, b.seed) == (3, 9, 2, 4)
    base = AccountConfig(max_positions=5)
    assert b.account(base).exit.initial_stop_atr == 3.0 and a.account(base).exit.initial_stop_atr == 1.5
    assert a.account_key(base) != b.account_key(base)
    assert a.config_key(a.candidates()[0]).startswith("a:t1/")


@pytest.mark.parametrize("bad", [
    {"id": "a", "grid": GRID, "seed": 1},  # no budget: every tunable comes from config
    {"id": "a", "grid": GRID, "budget": 1},  # no seed
    {"id": "a", "kind": "nope", "grid": GRID, "budget": 1, "seed": 1},
    {"id": "a", "grid": GRID, "budget": 1, "seed": 1, "account": {"no_such_field": 1}},
])
def test_registry_rejects_bad_entries(bad):
    with pytest.raises(ValueError):
        load_strategies({"strategies": [bad]})


def test_registry_rejects_duplicates_and_empty():
    e = {"id": "a", "kind": "breakout", "grid": GRID, "budget": 1, "seed": 1}
    with pytest.raises(ValueError, match="duplicate"):
        load_strategies({"strategies": [e, e]})
    with pytest.raises(ValueError, match="no strategies"):
        load_strategies({})


def test_budget_and_seed_select_candidates_deterministically():
    full = spec(budget=100).candidates()
    assert len(full) == 8
    a, a2 = spec(budget=3, seed=1).candidates(), spec(budget=3, seed=1).candidates()
    b = spec(budget=3, seed=2).candidates()
    assert len(a) == 3 and a == a2 and set(a) <= set(full) and a != b


# --------------------------------------------------------------------------------------- scheduler
def test_two_strategies_build_shared_indicators_once(tmp_path, env):
    a, b = spec("a"), spec("b")
    both = env.scheduler([a, b]).run()
    solo = alone(tmp_path, a, "solo")
    n = len(env.dirs)
    assert both.report["shared"]["panel_chunks_opened"] == n and env.loads == list(range(n))
    shared, solo_store = both.report["shared"]["indicator_store"], solo.report["shared"]["indicator_store"]
    for layer in ("indicator", "signal"):
        assert shared[layer]["misses"] == solo_store[layer]["misses"] > 0  # B built nothing new
    b_store = both.report["strategies"]["b"]["indicator_store"]
    assert all(b_store[layer]["misses"] == 0 for layer in b_store)
    assert both.report["strategies"]["a"]["indicator_store"]["indicator"]["misses"] > 0
    assert shared["indicator"]["new_chunks"] == n and shared["indicator"]["bytes_written"] > 0


def test_identical_configs_across_strategies_hit_and_different_exits_miss(env):
    a, b = spec("a"), spec("b")
    c = spec("c", account={"exit": {"initial_stop_atr": 3.0}})
    rep = env.scheduler([a, b, c]).run().report["strategies"]
    n = len(env.dirs)
    assert rep["a"]["dedupe"]["replayed"] > 0
    assert rep["b"]["dedupe"]["replayed"] == 0 and rep["b"]["dedupe"]["store_hits"] == rep["a"]["dedupe"]["replayed"]
    assert rep["b"]["return_paths"]["hits"] == rep["b"]["dedupe"]["units"] == n * 8
    assert rep["c"]["dedupe"]["replayed"] > 0 and rep["c"]["dedupe"]["store_hits"] == 0  # settings differ: no sharing
    assert rep["c"]["dedupe"]["replayed"] == rep["a"]["dedupe"]["replayed"]


def test_artifact_identical_to_running_alone(tmp_path, env):
    a, b = spec("a", budget=5, seed=3), spec("b", account={"exit": {"initial_stop_atr": 3.0}}, seed=8, budget=6)
    both = env.scheduler([a, b]).run()
    for s, tag in ((a, "sa"), (b, "sb")):
        solo = alone(tmp_path, s, tag).artifacts[s.strategy_id]
        got = both.artifacts[s.strategy_id]
        assert got.digest() == solo.digest()
        assert got.returns.shape == (min(s.budget, 8), 10)
        assert got.returns.tobytes() == solo.returns.tobytes()
    assert both.artifacts["a"].config_keys[0].startswith("a:t1/")


def test_resume_after_kill_between_chunks_does_not_duplicate(tmp_path, env):
    a, b = spec("a"), spec("b", account={"exit": {"initial_stop_atr": 3.0}})
    ref = alone_pair(tmp_path, a, b)

    def killing_loader(i: int) -> OpenedChunk:
        if i == 1:
            raise KeyboardInterrupt("killed")
        return env.load(i)

    with pytest.raises(KeyboardInterrupt):
        env.scheduler([a, b], loader=killing_loader).run()
    assert env.loads == [0]
    first = replays(env.root / "cache")
    env.loads.clear()
    res = env.scheduler([a, b]).run()  # new cache object over the same files, same progress dir
    assert env.loads == [1] and res.report["chunks"]["resumed"] == [0] and res.report["chunks"]["processed"] == [1]
    assert first + res.report["shared"]["dedupe"]["replayed"] == ref.report["shared"]["dedupe"]["replayed"]
    for sid in ("a", "b"):
        assert res.artifacts[sid].digest() == ref.artifacts[sid].digest()
    # a third run finds everything finished
    env.loads.clear()
    again = env.scheduler([a, b]).run()
    assert env.loads == [] and again.report["chunks"]["resumed"] == [0, 1]
    assert again.artifacts["a"].digest() == ref.artifacts["a"].digest()


def test_resume_after_kill_mid_chunk_replays_nothing_twice(tmp_path, env):
    a = spec("a")
    state = {"calls": 0}

    def flaky(panel, cfg, cache):
        if state["calls"] >= 0:
            state["calls"] += 1
            if state["calls"] == 8 + 4:  # inside chunk 1, after four of its eight configs
                raise RuntimeError("killed mid chunk")
        return signal_mask(panel, cfg, cache)

    b = spec("b", fn=flaky)
    ref = alone_pair(tmp_path, a, spec("b"))
    with pytest.raises(RuntimeError, match="mid chunk"):
        env.scheduler([a, b]).run()
    first = replays(env.root / "cache")  # chunk 0 done for both; chunk 1 never reached the cache for b
    state["calls"] = -10**9  # no more failures
    res = env.scheduler([a, b]).run()
    assert res.report["chunks"]["resumed"] == [0]
    assert first + res.report["shared"]["dedupe"]["replayed"] == ref.report["shared"]["dedupe"]["replayed"]
    assert res.artifacts["b"].digest() == ref.artifacts["b"].digest()


def test_changed_seed_does_not_reuse_progress(env):
    env.scheduler([spec("a", budget=3, seed=1)]).run()
    env.loads.clear()
    res = env.scheduler([spec("a", budget=3, seed=2)]).run()
    assert res.report["chunks"]["resumed"] == [] and env.loads == [0, 1]


def test_corrupt_progress_file_redoes_that_chunk(env):
    s = spec("a")
    sched = env.scheduler([s])
    ref = sched.run()
    sched.progress_dir.joinpath("chunk-00001.npz").write_bytes(b"torn")
    env.loads.clear()
    res = env.scheduler([s]).run()
    assert env.loads == [1] and res.artifacts["a"].digest() == ref.artifacts["a"].digest()


def test_cutoff_guard_still_raises(env):
    with pytest.raises(CutoffViolation):
        env.scheduler([spec("a")], cutoff="2024-03-08").run()


def test_scheduler_rejects_session_granularity(env):
    with pytest.raises(NotImplementedError):
        env.scheduler([spec("a")], cache=EvalCache(env.root / "c2", granularity="session"))


# --------------------------------------------------------------------------------------- helpers
def alone_pair(tmp_path, a, b):
    return Env(tmp_path / "ref").scheduler([a, b]).run()


def replays(cache_root) -> int:
    """Return paths stored so far (each stored path was replayed exactly once)."""
    return EvalCache(cache_root).dedupe_stats()["path_entries"]


def test_session_arrays_are_float64_and_finite(env):
    art = env.scheduler([spec("a")]).run().artifacts["a"]
    assert art.returns.dtype == np.float64 and np.isfinite(art.returns).all()
