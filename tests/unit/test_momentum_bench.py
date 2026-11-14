"""Tests for the E1 benchmark harness (scripts/momentum/bench.py) on the real account engine and panel loader."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "momentum" / "bench.py"
WARMUP = 5  # small history prefix keeps the pure-Python indicator cost low


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("momentum_bench", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["momentum_bench"] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def panel_paths(bench, tmp_path_factory):
    paths, build_s = bench.make_panel(tmp_path_factory.mktemp("panel"), 6, 3, seed=0)
    assert build_s >= 0
    return paths


@pytest.fixture(scope="module")
def long_paths(bench, tmp_path_factory):
    return bench.make_panel(tmp_path_factory.mktemp("panel5"), 6, 5, seed=0)[0]


def test_machine_profile_has_core_fields(bench, tmp_path):
    p = bench.machine_profile(tmp_path)
    assert p["cores_logical"] >= 1 and p["ram_total_gb"] > 0 and p["scratch_free_gb"] > 0


def test_sample_configs_seeded_and_distinct(bench):
    a, b = bench.sample_configs(256, 3), bench.sample_configs(256, 3)
    assert a == b and len(set(a)) == 256
    assert a != bench.sample_configs(256, 4)
    with pytest.raises(ValueError):
        bench.sample_configs(10**7, 0)


def test_week_panel_prefix_is_history_only(bench, panel_paths):
    p0, w0 = bench.build_week_panel(panel_paths, 0, WARMUP)
    p2, w2 = bench.build_week_panel(panel_paths, 2, WARMUP)
    assert w0 == 0  # first chunk has no history
    assert w2 == WARMUP
    sessions = np.unique(np.asarray(p2.session_index))
    assert len(sessions) in (WARMUP + 4, WARMUP + 5) and p2.n_symbols == 6  # MLK week has 4 sessions
    assert p2.n_minutes == p2.close.shape[1]


def test_replay_deterministic_across_pools_and_cache(bench, panel_paths):
    kernel = bench.resolve_kernel("python")
    cfgs = bench.sample_configs(3, 1)
    digests = []
    for workers, pool in ((1, "serial"), (2, "thread")):
        with bench.Runner(panel_paths, kernel, workers, pool, WARMUP) as r:
            cold = bench.run_pass(r, [2], cfgs)
            warm = bench.run_pass(r, [2], cfgs)
        assert cold["digest"] == warm["digest"]
        assert warm["cache_hit_rate"] > cold["cache_hit_rate"]
        digests.append(cold["digest"])
    assert digests[0] == digests[1]


def test_step1_deterministic_rerun(bench, tmp_path):
    r = bench.step1(tmp_path, bench.resolve_kernel("python"), 0, WARMUP, n_cands=2)
    assert r["deterministic"] is True and r["sessions_returned"] == 5


def test_fast_kernel_missing_is_clear_error(bench, monkeypatch):
    monkeypatch.setitem(sys.modules, "shpe_research.trade.account_fast", None)  # forces ImportError
    with pytest.raises(SystemExit, match="account_fast"):
        bench.resolve_kernel("fast")


def test_pool_choice(bench):
    py, fast = bench.Kernel("python", len, False), bench.Kernel("fast", len, True)
    assert bench.choose_pool(py, 1, "auto") == "serial"
    assert bench.choose_pool(py, 8, "auto") == "process"
    assert bench.choose_pool(fast, 8, "auto") == "thread"
    assert bench.choose_pool(fast, 8, "process") == "process"


def test_budget_gate_skips_big_cells_with_reason(bench):
    big = bench.estimate_cell(1000, 10, 16, "process")
    why = bench.skip_reason(big, 11.0, 30.0, 1e12)
    assert why is not None and "exceeds" in why
    small = bench.estimate_cell(12, 0.05, 1, "serial")
    assert bench.skip_reason(small, 11.0, 30.0, 1e12) is None
    assert "free space" in bench.skip_reason(small, 11.0, 30.0, 1.0)
    assert "disk" in bench.skip_reason(bench.estimate_cell(1000, 10, 1, "serial"), 1e6, 5.0, 1e12)


def test_projection_math_with_and_without_cache(bench):
    params = {"weeks": 3, "policies": 3, "seeds": 2, "budget": 10, "carry_over": 0.5,
              "policies_share_replays": True}
    p = bench.project(2.0, window_weeks=5, params=params)
    cands = 20
    assert p["without_cache"]["candidate_weeks"] == 3 * 3 * cands * 5
    first, step = cands * 5, cands * (1 + 0.5 * 4)
    assert p["with_cache"]["candidate_weeks"] == pytest.approx(first + 2 * step)
    assert p["with_cache"]["full_run_hours_2x_reserve"] == pytest.approx((first + 2 * step) * 2 * 2 / 3600, abs=0.01)
    assert p["with_cache"]["candidate_weeks"] < p["without_cache"]["candidate_weeks"]
    unshared = bench.project(2.0, window_weeks=5, params={**params, "policies_share_replays": False})
    assert unshared["with_cache"]["candidate_weeks"] == pytest.approx(3 * (first + 2 * step))


STAND_IN_PARAMS = {"search_replay_fraction": 1.0, "finalists": 2, "validation_sessions": 6}


def _cutoff(bench, long_paths, tmp_path, weeks, cfgs, params=STAND_IN_PARAMS, cache=None):
    kernel = bench.resolve_kernel("python")
    ctx = bench.make_context(None, kernel, "synthetic-test")
    cache = cache or bench.EvalCache(tmp_path / "cache")
    with bench.Runner(long_paths, kernel, 1, "serial", WARMUP) as r:
        return bench.stand_in_cutoff(r, cache, ctx, long_paths, cfgs, weeks, params, seed=0), cache


def test_stand_in_cutoff_deterministic_and_warm_reuse(bench, long_paths, tmp_path):
    cfgs = bench.sample_configs(4, 5)
    cold, cache = _cutoff(bench, long_paths, tmp_path, [1, 2], cfgs)
    assert cold["new_chunks"] == 8 and cold["lookup_hit_rate"] == 0.0 and cold["sessions"] >= 9
    assert set(cold["chosen"]) == set(bench.POLICIES) and all(len(v) == 2 for v in cold["finalists"].values())
    assert all(0.55 < e < 1.0 for k, e in cold["ess"].items() if k != "uniform")  # ESS bisection ~60% (+ 20% mix)
    warm, _ = _cutoff(bench, long_paths, tmp_path, [1, 2], cfgs, cache=cache)
    assert warm["new_chunks"] == 0 and warm["lookup_hit_rate"] == 1.0 and warm["replay_s"] == 0.0
    assert warm["digest"] == cold["digest"] and warm["chosen"] == cold["chosen"]
    fresh, _ = _cutoff(bench, long_paths, tmp_path / "other", [1, 2], cfgs)
    assert fresh["digest"] == cold["digest"]  # same inputs, new cache: identical selection


def test_advancing_one_week_replays_one_chunk_per_config(bench, long_paths, tmp_path):
    cfgs = bench.sample_configs(3, 6)
    first, cache = _cutoff(bench, long_paths, tmp_path, [1, 2], cfgs)
    nxt, _ = _cutoff(bench, long_paths, tmp_path, [2, 3], cfgs, cache=cache)
    assert first["new_chunks"] == 6 and nxt["new_chunks"] == 3 and nxt["new_chunks_per_config"] == 1.0
    assert nxt["lookup_hit_rate"] == 0.5 and cache.entries() == 9


def test_search_replay_fraction_halves_replays(bench, long_paths, tmp_path):
    cfgs = bench.sample_configs(4, 7)
    res, _ = _cutoff(bench, long_paths, tmp_path, [1, 2], cfgs, {**STAND_IN_PARAMS, "search_replay_fraction": 0.5})
    assert res["candidates"] == 2 and res["new_chunks"] == 4


def test_projection_scenario_knobs_and_measured_inputs(bench):
    params = {**bench.DEFAULT_PARAMS, "weeks": 3, "seeds": 2, "budget": 10}
    base = bench.project(1.0, window_weeks=10, params=params)
    half = bench.project(1.0, window_weeks=10, params={**params, "search_replay_fraction": 0.5})
    assert half["without_cache"]["candidate_weeks"] == base["without_cache"]["candidate_weeks"] / 2
    meas = bench.project(1.0, window_weeks=10, params=params, measured={"new_chunks_per_week": 3.0})
    assert meas["with_cache"]["candidate_weeks"] > base["with_cache"]["candidate_weeks"]
    assert base["label"] == bench.LABEL and "stand-in selection" in bench.LABEL
    more_val = bench.project(1.0, window_weeks=10, params={**params, "finalists": 24})
    assert more_val["with_cache"]["validation_candidate_weeks"] == 2 * base["with_cache"]["validation_candidate_weeks"]


def test_render_markdown_labels_stand_in(bench):
    result = {"meta": {"kernel": "python", "pool_rule": "x", "smoke": True, "ram_budget_gb": 11,
                       "disk_budget_gb": 30, "panel_source": "synthetic"},
              "profile": {"cpu": "cpu", "cores_logical": 16, "ram_total_gb": 16}, "params": {}, "steps": {},
              "matrix": []}
    assert result and bench.render_markdown(result).splitlines()[0].endswith(bench.LABEL)


def test_render_markdown_reports_skips(bench):
    result = {
        "meta": {"kernel": "python", "pool_rule": "x", "smoke": True, "ram_budget_gb": 11, "disk_budget_gb": 30,
                 "panel_source": "synthetic"},
        "profile": {"cpu": "cpu", "cores_logical": 16, "ram_total_gb": 16},
        "params": {}, "steps": {},
        "matrix": [{"n": 1000, "years": 10, "skipped": "estimated RAM 99.0 GB exceeds budget 11.0 GB"}],
    }
    md = bench.render_markdown(result)
    assert "SKIPPED: estimated RAM 99.0 GB" in md


def _counting_kernel(bench):
    """Python oracle behind a counting ``prepare`` hook: records preparations and the object the kernel receives."""
    py = bench.resolve_kernel("python")
    seen: dict[str, list] = {"prepared": [], "received": []}

    def prepare(panel, ranking, lookback):
        seen["prepared"].append((id(panel), ranking, lookback))
        return panel

    def fn(panel, mask, cfg, **kw):
        seen["received"].append(id(panel))
        return py.fn(panel, mask, cfg, **kw)

    return bench.Kernel("fast", fn, True, prepare), seen


def test_prepared_panel_built_once_per_chunk_across_configs(bench, long_paths):
    kernel, seen = _counting_kernel(bench)
    cfgs = bench.sample_configs(4, 9)
    with bench.Runner(long_paths, kernel, 1, "serial", WARMUP) as r:
        first = bench.run_pass(r, [2, 3], cfgs)
        assert len(seen["prepared"]) == 2 and first["prepares"] == 2  # 2 chunks, not 2 x 4 configs
        assert len(seen["received"]) == 8
        assert len(set(seen["received"])) == 2  # every config of a chunk got the same prepared object
        again = bench.run_pass(r, [2, 3], cfgs)
        assert len(seen["prepared"]) == 2 and again["prepares"] == 0 and again["prepare_s"] == 0.0
        assert again["digest"] == first["digest"]
        bench.run_pass(r, [4], cfgs[:1])  # keep=2 evicts week 2: bounded memory
        assert set(r.ctx["store"].prepared) == {3, 4}
    assert seen["prepared"][0][1:] == ("dollar_volume_20d", 20)


def test_python_kernel_gets_raw_panel_and_no_prepare_time(bench, panel_paths):
    with bench.Runner(panel_paths, bench.resolve_kernel("python"), 1, "serial", WARMUP) as r:
        st = bench.run_pass(r, [2], bench.sample_configs(2, 1))
    assert st["prepares"] == 0 and st["prepare_s"] == 0.0 and r.ctx["store"].prepared == {}


def test_thread_pool_prepares_each_chunk_once(bench, long_paths):
    kernel, seen = _counting_kernel(bench)
    with bench.Runner(long_paths, kernel, 3, "thread", WARMUP) as r:
        st = bench.run_pass(r, [2, 3], bench.sample_configs(6, 2))
    assert len(seen["prepared"]) == 2 and st["prepares"] == 2


def test_stand_in_cutoff_reports_prepare_stage(bench, long_paths, tmp_path):
    kernel, seen = _counting_kernel(bench)
    cfgs = bench.sample_configs(4, 5)
    ctx = bench.make_context(None, kernel, "synthetic-test")
    with bench.Runner(long_paths, kernel, 1, "serial", WARMUP) as r:
        res = bench.stand_in_cutoff(r, bench.EvalCache(tmp_path / "c"), ctx, long_paths, cfgs, [1, 2],
                                    STAND_IN_PARAMS, seed=0)
    # replay: 2 chunks once for 4 configs; validation of the same chunks reuses the kept prepared panels
    assert res["prepares"] == len(seen["prepared"]) == 2 and res["prepare_s"] >= 0.0
    assert bench._stage_row(res)["prepares"] == 2


def test_projection_charges_prepare_once_per_chunk(bench):
    params = {"weeks": 3, "policies": 3, "seeds": 2, "budget": 10, "carry_over": 0.5,
              "policies_share_replays": True, "finalists": 2, "validation_sessions": 10}
    base = bench.project(1.0, window_weeks=5, params=params)
    m = bench.project(1.0, window_weeks=5, params=params, measured={"prepare_s_per_chunk": 3600.0})
    val = 3 * 2  # K x ceil(10/5) validation chunks
    assert m["with_cache"]["prepare_chunks"] == 5 + 2 * 1.0 + val
    assert m["without_cache"]["prepare_chunks"] == 3 * 5 + val
    extra = m["with_cache"]["full_run_hours_2x_reserve"] - base["with_cache"]["full_run_hours_2x_reserve"]
    assert extra == pytest.approx(m["with_cache"]["prepare_chunks"] * 2, abs=0.02)  # 1 h per chunk x 2x reserve
    assert base["with_cache"]["prepare_s"] == 0.0
