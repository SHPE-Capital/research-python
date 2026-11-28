"""E1 benchmark harness and compute projection (momentum plan, task E1) on the REAL pieces.

Uses the real account engine (`trade.account.simulate_account`, or the Numba `trade.account_fast` kernel with
`--kernel fast`, imported lazily), the B5 signal masks / `IndicatorCache`, the A6 chunked panel
(`data.panel`) and the 0-B config grid. Panels are synthetic (`generate_synthetic_panel`) unless `--panel-dir`
points at a real chunk root for steps 3-4.

Unit of work: one *candidate-week* = one config replayed through the account over one week chunk plus a
20-session history prefix (the D6 week-chunk unit; sessions restart from a fixed reference equity, so chunks are
independent and cacheable). A *candidate-window* = the same config over every week chunk of the history window.

Steps: 1 one stock, determinism; 2 30 stocks x 20 sessions load + indicator profile; 3 calibration cell
(stand-in calibration cutoff on an early and a late window, cold/warm); 4 consecutive weekly cutoffs through the
D6 `calibration.cache.EvalCache` (week-chunk return paths); plus the scale
matrix (N x years x threads) and the full-run projection with and without the week-chunk cache.

Run natively (not in a CPU-capped container) with nothing else on the machine. `--smoke` finishes in about a
minute; it is for tests, its numbers mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from shpe_research.calibration.standin.cache import CacheContext, ChunkKey, ChunkValue, EvalCache, account_hash
from shpe_research.data.calendar import get_calendar
from shpe_research.data.panel import generate_synthetic_panel, list_chunks, open_panel_chunk, read_meta
from shpe_research.strategies.momentum.breakout.grid import Config, config_id, enumerate_configs
from shpe_research.strategies.momentum.breakout.indicator_cache import IndicatorCache
from shpe_research.strategies.momentum.breakout.signals import signal_mask
from shpe_research.trade.account_types import AccountConfig, MarketPanel

OUT_DIR = Path("studies/momentum/rm9-weekly-calibration/bench_standin")  # kept apart from bench.py E1 outputs
WEEKEND_TARGET_HOURS = 24.0
RERUN_RESERVE = 2.0
WARMUP_SESSIONS = 20
REFERENCE_EQUITY = 100_000.0
FIRST_MONDAY = pd.Timestamp("2020-01-06")
MINUTES_PER_SESSION = 390  # (prefix weeks = ceil(warmup sessions / 5), see ``prefix_weeks``)
SESSIONS_PER_WEEK = 5

# Rough byte costs per (symbol x minute) cell, used ONLY to decide whether a cell fits the budget.
EST_PANEL_B = 21  # 5 float32 fields + bool eligible
EST_CACHE_B = 60  # indicator + signal arrays held by IndicatorCache for one week
EST_WORKER_B = 110  # float64 copies, transposed mask and ranking inside the account loop
EST_BASE_BYTES = 500e6

DEFAULT_PARAMS: dict[str, Any] = {
    "weeks": 52,  # walk-forward cutoffs in the full run
    "policies": 3,
    "seeds": 3,
    "budget": 2048,
    "carry_over": 0.5,  # fraction of a cutoff's candidates already evaluated at the previous cutoff
    "policies_share_replays": True,  # weighting policies reuse the same replayed paths (D6)
    "search_replay_fraction": 1.0,  # share of candidates replayed in the search (0.5 = a surrogate halves replays)
    "finalists": 12,  # top-J finalists per policy sent to validation (stand-in for D5 acceptance)
    "validation_sessions": 63,  # most recent sessions replayed (not from the cache) to pick the final config
}
LABEL = "compute cost with stand-in selection (synthetic bars, not the final run time)"
POLICIES = ("uniform", "recency", "similarity")
ESS_TARGET = 0.60
UNIFORM_MIX = 0.20


# ------------------------------------------------------------------------------------------ machine / memory

def machine_profile(scratch: Path | None = None) -> dict:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(scratch or Path.cwd())
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cpu": platform.processor(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 1e9, 1),
        "ram_available_gb": round(vm.available / 1e9, 1),
        "scratch_free_gb": round(disk.free / 1e9, 1),
    }


def _rss_bytes(proc: psutil.Process, children: bool) -> tuple[int, int]:
    """(own rss, summed children rss); tolerant of processes that vanish mid-sample."""
    own = proc.memory_info().rss
    kids = 0
    if children:
        for c in proc.children(recursive=True):
            try:
                kids += c.memory_info().rss
            except psutil.Error:
                pass
    return own, kids


class RssMonitor:
    """Samples RSS (parent and children) on a thread; the peak is read after ``stop``."""

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.baseline = 0
        self.peak_total = 0
        self.peak_children = 0

    def _sample(self) -> None:
        own, kids = _rss_bytes(self._proc, True)
        self.peak_total = max(self.peak_total, own + kids)
        self.peak_children = max(self.peak_children, kids)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> RssMonitor:
        self.baseline = self._proc.memory_info().rss
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def rss_report(mon: RssMonitor, workers: int, pool: str) -> dict:
    """Peak RAM total, and per worker (children for processes; increment over baseline / workers for threads)."""
    if pool == "process":
        per = mon.peak_children / max(workers, 1)
    else:
        per = max(mon.peak_total - mon.baseline, 0) / max(workers, 1)
    return {
        "peak_total_mb": round(mon.peak_total / 1e6, 1),
        "baseline_mb": round(mon.baseline / 1e6, 1),
        "peak_per_worker_mb": round(per / 1e6, 1),
    }


# ------------------------------------------------------------------------------------------ kernel selection

@dataclass(frozen=True)
class Kernel:
    name: str
    fn: Callable[..., Any]
    releases_gil: bool
    # hoists the per-panel work (``account_fast.prepare_panel``); None for the python oracle (raw panel)
    prepare: Callable[..., Any] | None = None


def resolve_kernel(name: str) -> Kernel:
    """``python``: the pure-Python oracle. ``fast``: ``trade.account_fast``, imported lazily (needs w3-fast)."""
    if name == "python":
        from shpe_research.trade.account import simulate_account

        return Kernel("python", simulate_account, False)
    if name == "fast":
        try:
            import importlib

            mod = importlib.import_module("shpe_research.trade.account_fast")
        except ImportError as e:
            raise SystemExit(f"--kernel fast needs shpe_research.trade.account_fast (not merged yet): {e}") from e
        fn = getattr(mod, "simulate_account_fast", None) or mod.simulate_account
        return Kernel("fast", fn, bool(getattr(mod, "RELEASES_GIL", True)), getattr(mod, "prepare_panel", None))
    raise ValueError(f"unknown kernel {name!r}")


def choose_pool(kernel: Kernel, workers: int, override: str) -> str:
    if workers <= 1:
        return "serial"
    if override != "auto":
        return override
    return "thread" if kernel.releases_gil else "process"


# ------------------------------------------------------------------------------------------ panel helpers

def prefix_weeks(warmup: int) -> int:
    return max(1, math.ceil(warmup / SESSIONS_PER_WEEK))


def make_panel(root: Path, n_symbols: int, n_weeks: int, seed: int = 0) -> tuple[list[Path], float]:
    """Synthetic week chunks (``n_weeks`` ISO weeks from a fixed Monday); returns (paths, build seconds)."""
    end = FIRST_MONDAY + pd.Timedelta(weeks=n_weeks) - pd.Timedelta(days=1)
    sessions = get_calendar().sessions(FIRST_MONDAY, end)
    t = time.perf_counter()
    paths = generate_synthetic_panel(root, n_symbols, sessions, seed=seed)
    return paths, time.perf_counter() - t


def dir_bytes(paths: Sequence[Path]) -> int:
    return sum(f.stat().st_size for p in paths for f in Path(p).iterdir())


def build_week_panel(paths: Sequence[Path], k: int, warmup: int = WARMUP_SESSIONS) -> tuple[MarketPanel, int]:
    """Chunk ``k`` with up to ``warmup`` sessions of earlier chunks prepended. Returns (panel, warmup sessions)."""
    cur = open_panel_chunk(paths[k])
    cur_first = int(np.asarray(cur.session_index)[0])
    pieces: list[MarketPanel] = []
    have = 0
    j = k - 1
    while have < warmup and j >= 0:
        pieces.append(open_panel_chunk(paths[j]))
        have += len(np.unique(np.asarray(pieces[-1].session_index)))
        j -= 1
    if not pieces:
        return cur, 0
    pieces.reverse()
    parts = [*pieces, cur]
    sidx = np.concatenate([np.asarray(p.session_index) for p in parts])
    first_keep = max(cur_first - warmup, int(sidx[0]))
    lo = int(np.searchsorted(sidx, first_keep, side="left"))
    cat = {f: np.concatenate([np.asarray(getattr(p, f)) for p in parts], axis=1)[:, lo:]
           for f in ("open", "high", "low", "close", "volume", "eligible")}
    panel = MarketPanel(asset_ids=cur.asset_ids, session_index=sidx[lo:], **cat)
    return panel, cur_first - first_keep


_ALL_CONFIGS: list[Config] | None = None


def all_configs() -> list[Config]:
    global _ALL_CONFIGS
    if _ALL_CONFIGS is None:
        _ALL_CONFIGS = list(enumerate_configs())
    return _ALL_CONFIGS


def sample_configs(n: int, seed: int) -> list[Config]:
    allc = all_configs()
    if n > len(allc):
        raise ValueError(f"asked for {n} configs, grid has {len(allc)}")
    idx = np.random.default_rng(seed).choice(len(allc), size=n, replace=False)
    return [allc[int(i)] for i in idx]


def account_cfg() -> AccountConfig:
    return AccountConfig(search_replay_reference_equity=REFERENCE_EQUITY)


# ------------------------------------------------------------------------------------------ replay workers

class WeekStore:
    """Per-process store of the most recent week panels and their IndicatorCaches (thread-safe build)."""

    def __init__(self, paths: Sequence[str], warmup: int = WARMUP_SESSIONS, keep: int = 2) -> None:
        self.paths = [Path(p) for p in paths]
        self.warmup = warmup
        self.keep = keep
        self.lock = threading.Lock()
        self.items: dict[int, tuple[MarketPanel, int, IndicatorCache]] = {}
        self.prepared: dict[int, Any] = {}  # week -> PreparedPanel; dropped with its week item (bounded by ``keep``)
        self.build_s = 0.0
        self.prepare_s = 0.0
        self.prepare_count = 0
        self.hits: Counter[str] = Counter()  # from evicted caches
        self.misses: Counter[str] = Counter()

    def get(self, k: int) -> tuple[MarketPanel, int, IndicatorCache]:
        with self.lock:
            if k not in self.items:
                t = time.perf_counter()
                panel, warm = build_week_panel(self.paths, k, self.warmup)
                self.build_s += time.perf_counter() - t
                self.items[k] = (panel, warm, IndicatorCache(panel))
                while len(self.items) > self.keep:
                    oldk = next(iter(self.items))
                    old = self.items.pop(oldk)[2]
                    self.prepared.pop(oldk, None)
                    self.hits.update(old.hits)
                    self.misses.update(old.misses)
            return self.items[k]

    def get_prepared(self, k: int, kernel: Kernel, cfg: AccountConfig) -> tuple[Any, float]:
        """The week's panel as the kernel wants it, plus the seconds spent preparing it by *this* call.

        The fast kernel gets a ``PreparedPanel`` built once per week chunk (every config shares it); the python
        oracle gets the raw panel (0 s).
        """
        panel = self.get(k)[0]
        if kernel.prepare is None:
            return panel, 0.0
        with self.lock:
            if k in self.prepared:
                return self.prepared[k], 0.0
            t = time.perf_counter()
            prep = kernel.prepare(panel, cfg.ranking, cfg.liquidity_lookback)
            dt = time.perf_counter() - t
            self.prepare_s += dt
            self.prepare_count += 1
            if k in self.items:  # evicted by a concurrent get: still usable by this task, just not kept
                self.prepared[k] = prep
            return prep, dt

    def totals(self) -> tuple[int, int]:
        h, m = Counter(self.hits), Counter(self.misses)
        for _, _, c in self.items.values():
            h.update(c.hits)
            m.update(c.misses)
        return sum(h.values()), sum(m.values())

    def hits_by_kind(self) -> dict[str, tuple[int, int]]:
        h, m = Counter(self.hits), Counter(self.misses)
        for _, _, c in self.items.values():
            h.update(c.hits)
            m.update(c.misses)
        return {k: (h[k], m[k]) for k in sorted(set(h) | set(m))}


_CTX: dict[str, Any] = {}


def _init_worker(paths: list[str], kernel_name: str, warmup: int) -> None:
    _CTX["store"] = WeekStore(paths, warmup)
    _CTX["kernel"] = resolve_kernel(kernel_name)
    _CTX["cfg"] = account_cfg()


def replay_task(week: int, configs: tuple[Config, ...], ctx: dict[str, Any] | None = None) -> dict:
    """Replay ``configs`` on week chunk ``week``; returns daily returns, trade counts and timing."""
    c = ctx if ctx is not None else _CTX
    store: WeekStore = c["store"]
    panel, warm, cache = store.get(week)
    prep, prepare_s = store.get_prepared(week, c["kernel"], c["cfg"])
    h0, m0 = sum(cache.hits.values()), sum(cache.misses.values())
    t_mask = t_sim = 0.0
    out = []
    counters = []
    for cfg in configs:
        t = time.perf_counter()
        mask = signal_mask(panel, cfg, cache)
        t_mask += time.perf_counter() - t
        t = time.perf_counter()
        res = c["kernel"].fn(prep, mask, c["cfg"], warmup_sessions=warm)
        t_sim += time.perf_counter() - t
        out.append((np.asarray(res.daily_returns, dtype=np.float64), len(res.ledger)))
        counters.append((len(res.rejections), int(res.ambiguous_bars), int(res.unresolved_positions)))
    return {
        "week": week, "results": out, "counters": counters, "mask_s": t_mask, "sim_s": t_sim,
        "prepare_s": prepare_s, "prepares": int(prepare_s > 0),
        "hits": sum(cache.hits.values()) - h0, "misses": sum(cache.misses.values()) - m0,
        "pid_rss": psutil.Process().memory_info().rss,
    }


class Runner:
    """Runs (week, configs) tasks serially, on threads sharing one WeekStore, or on processes (memmapped panel)."""

    def __init__(self, paths: Sequence[Path], kernel: Kernel, workers: int, pool: str,
                 warmup: int = WARMUP_SESSIONS) -> None:
        self.paths = [str(p) for p in paths]
        self.kernel = kernel
        self.workers = max(workers, 1)
        self.pool = pool
        self.ctx: dict[str, Any] = {}
        self.ex: Any = None
        self.last_prepare_s = 0.0  # prepare_panel seconds / chunk preparations of the latest run()
        self.last_prepares = 0
        if pool in ("serial", "thread"):
            self.ctx = {"store": WeekStore(self.paths, warmup), "kernel": kernel, "cfg": account_cfg()}
        if pool == "thread":
            self.ex = ThreadPoolExecutor(self.workers)
        elif pool == "process":
            self.ex = ProcessPoolExecutor(self.workers, initializer=_init_worker,
                                          initargs=(self.paths, kernel.name, warmup))

    def close(self) -> None:
        if self.ex is not None:
            self.ex.shutdown()

    def __enter__(self) -> Runner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def slices(self, weeks: Sequence[int], configs: Sequence[Config]) -> list[tuple[int, tuple[Config, ...]]]:
        step = max(1, math.ceil(len(configs) / self.workers))
        return [(w, tuple(configs[i:i + step])) for w in weeks for i in range(0, len(configs), step)]

    def run(self, tasks: list[tuple[int, tuple[Config, ...]]]) -> tuple[list[dict], float]:
        """Run tasks; returns (outs, replay wall seconds *excluding* per-chunk prepare).

        Prepare time and count of this call are left in ``last_prepare_s`` / ``last_prepares``. Serial and thread
        pools prepare each chunk once up front (exact wall); process workers each prepare in-task, so their prepare
        wall is the summed worker seconds over the workers actually used.
        """
        t0 = time.perf_counter()
        prep_wall, n_prep = 0.0, 0
        if self.pool in ("serial", "thread"):
            store: WeekStore = self.ctx["store"]
            n0 = store.prepare_count
            for w in dict.fromkeys(w for w, _ in tasks):  # panel load stays in replay time; prepare is split out
                prep_wall += store.get_prepared(w, self.kernel, self.ctx["cfg"])[1]
            n_prep = store.prepare_count - n0
        if self.pool == "serial":
            outs = [replay_task(w, cs, self.ctx) for w, cs in tasks]
        elif self.pool == "thread":
            outs = list(self.ex.map(lambda a: replay_task(a[0], a[1], self.ctx), tasks))
        else:
            outs = list(self.ex.map(replay_task, [a[0] for a in tasks], [a[1] for a in tasks]))
            prep_wall = sum(o["prepare_s"] for o in outs) / max(min(self.workers, len(tasks)), 1)
            n_prep = sum(o["prepares"] for o in outs)
        wall = max(time.perf_counter() - t0 - prep_wall, 0.0)
        self.last_prepare_s = prep_wall
        self.last_prepares = n_prep
        return outs, wall


def pass_stats(outs: list[dict], wall: float, n_cands: int, n_weeks: int,
               prepare_s: float = 0.0, prepares: int = 0) -> dict:
    hits = sum(o["hits"] for o in outs)
    misses = sum(o["misses"] for o in outs)
    h = hashlib.sha256()
    for o in sorted(outs, key=lambda o: o["week"]):
        for dr, nt in o["results"]:
            h.update(dr.tobytes())
            h.update(np.int64(nt).tobytes())
    cw = max(n_cands * n_weeks, 1)
    return {
        "candidates": n_cands, "weeks": n_weeks, "wall_s": round(wall, 4),
        "s_per_candidate_week": wall / cw,  # replay only; prepare is reported (once per chunk) separately
        "prepare_s": round(prepare_s, 4), "prepares": prepares,
        "prepare_s_per_chunk": prepare_s / prepares if prepares else 0.0,
        "mask_cpu_s": round(sum(o["mask_s"] for o in outs), 4),
        "sim_cpu_s": round(sum(o["sim_s"] for o in outs), 4),
        "cache_hit_rate": round(hits / (hits + misses), 4) if hits + misses else 0.0,
        "trades": int(sum(nt for o in outs for _, nt in o["results"])),
        "digest": h.hexdigest()[:16],
    }


def run_pass(runner: Runner, weeks: Sequence[int], configs: Sequence[Config]) -> dict:
    outs, wall = runner.run(runner.slices(weeks, configs))
    return pass_stats(outs, wall, len(configs), len(weeks), runner.last_prepare_s, runner.last_prepares)


# ------------------------------------------------------------------------------------------ budget gate

def estimate_cell(n: int, years: float, workers: int, pool: str) -> dict:
    sessions = years * 252 + WARMUP_SESSIONS
    minutes = sessions * MINUTES_PER_SESSION
    disk = n * minutes * EST_PANEL_B + minutes * 12
    week_cells = n * (WARMUP_SESSIONS + SESSIONS_PER_WEEK) * MINUTES_PER_SESSION
    if pool == "process":
        ram = EST_BASE_BYTES * (1 + workers) + workers * week_cells * (EST_PANEL_B + EST_CACHE_B + EST_WORKER_B)
    else:
        ram = EST_BASE_BYTES + week_cells * (2 * (EST_PANEL_B + EST_CACHE_B) + workers * EST_WORKER_B)
    return {"est_disk_bytes": int(disk), "est_ram_bytes": int(ram),
            "est_panel_bytes_total": int(n * minutes * EST_PANEL_B)}


def skip_reason(est: dict, ram_gb: float, disk_gb: float, free_disk: float) -> str | None:
    if est["est_ram_bytes"] > ram_gb * 1e9:
        return f"estimated RAM {est['est_ram_bytes'] / 1e9:.1f} GB exceeds budget {ram_gb} GB"
    if est["est_disk_bytes"] > disk_gb * 1e9:
        return f"estimated disk {est['est_disk_bytes'] / 1e9:.1f} GB exceeds budget {disk_gb} GB"
    if est["est_disk_bytes"] > free_disk:
        return f"estimated disk {est['est_disk_bytes'] / 1e9:.1f} GB exceeds free space {free_disk / 1e9:.1f} GB"
    return None


# ------------------------------------------------------------------------------------------ projection

def project(per_cw_s: float, *, window_weeks: int, params: dict[str, Any],
            measured: dict[str, float] | None = None) -> dict:
    """Full-run projection from seconds per candidate-week (wall, at the measured thread count).

    Without the cache every (cutoff, policy, seed, budget candidate) replays the whole window. With the D6
    week-chunk cache a (config, chunk) is replayed once: the first cutoff replays whole windows, later cutoffs
    replay ``new_chunks_per_week`` new chunks for carried-over candidates (measured in step 4; default 1) and a
    whole window for new ones; policies share replays when ``policies_share_replays``.

    Scenario knobs: ``search_replay_fraction`` scales the replayed candidates (a surrogate halving replays = 0.5),
    ``finalists`` and ``validation_sessions`` size the per-cutoff validation replays (never cached).
    ``measured`` (from steps 3-4, stand-in costs) adds per-cutoff weights+score seconds per policy-candidate-week
    (``score_s_per_cw``), cache read seconds per chunk (``io_s_per_chunk``, with cache only), measured
    ``new_chunks_per_week`` and ``prepare_s_per_chunk`` (``prepare_panel`` once per chunk, not per config: charged
    per replayed chunk, plus the validation chunks of every cutoff). ``per_cw_s`` excludes prepare. Without
    ``measured`` only replay time is projected.
    """
    K, P, S, B = int(params["weeks"]), int(params["policies"]), int(params["seeds"]), int(params["budget"])
    carry = float(params["carry_over"])
    frac = float(params.get("search_replay_fraction", 1.0))
    F = int(params.get("finalists", 0))  # absent knobs: replay time only
    V = int(params.get("validation_sessions", 63))
    m = measured or {}
    new_per_week = float(m.get("new_chunks_per_week", 1.0))
    W = window_weeks
    cands = S * B * frac
    pol_cached = 1 if params["policies_share_replays"] else P
    nocache_cw = K * P * cands * W
    cached_first = pol_cached * cands * W
    cached_step = pol_cached * cands * (carry * new_per_week + (1 - carry) * W)
    cached_cw = cached_first + (K - 1) * cached_step
    val_cw = K * P * F * math.ceil(V / SESSIONS_PER_WEEK)  # per cutoff P*F finalists x validation chunks
    score_s = K * P * cands * W * float(m.get("score_s_per_cw", 0.0))
    io_s = K * cands * W * float(m.get("io_s_per_chunk", 0.0))
    val_chunks = K * math.ceil(V / SESSIONS_PER_WEEK) if F > 0 else 0
    prep_per_chunk = float(m.get("prepare_s_per_chunk", 0.0))
    prep_chunks_nocache = K * W + val_chunks
    prep_chunks_cached = W + (K - 1) * new_per_week + val_chunks  # carried-over candidates share the new chunk
    prep_nocache_s, prep_cached_s = prep_chunks_nocache * prep_per_chunk, prep_chunks_cached * prep_per_chunk

    def hours(cw: float, extra_s: float) -> float:
        return ((cw + val_cw) * per_cw_s + extra_s) * RERUN_RESERVE / 3600

    weekend_nocache = (P * cands * W + P * F * math.ceil(V / SESSIONS_PER_WEEK)) * per_cw_s / 3600
    weekend_cached = (cached_step + P * F * math.ceil(V / SESSIONS_PER_WEEK)) * per_cw_s / 3600
    return {
        "label": LABEL,
        "per_candidate_week_s": per_cw_s, "window_weeks": W,
        "per_candidate_window_s": per_cw_s * W,
        "with_cache": {"candidate_weeks": cached_cw, "validation_candidate_weeks": val_cw,
                       "prepare_chunks": prep_chunks_cached, "prepare_s": round(prep_cached_s, 1),
                       "full_run_hours_2x_reserve": round(hours(cached_cw, score_s + io_s + prep_cached_s), 2),
                       "weekend_job_hours": round(weekend_cached, 3),
                       "weekend_vs_24h": round(weekend_cached / WEEKEND_TARGET_HOURS, 4)},
        "without_cache": {"candidate_weeks": nocache_cw, "validation_candidate_weeks": val_cw,
                          "prepare_chunks": prep_chunks_nocache, "prepare_s": round(prep_nocache_s, 1),
                          "full_run_hours_2x_reserve": round(hours(nocache_cw, score_s + prep_nocache_s), 2),
                          "weekend_job_hours": round(weekend_nocache, 3),
                          "weekend_vs_24h": round(weekend_nocache / WEEKEND_TARGET_HOURS, 4)},
        "measured_inputs": m,
        "assumptions": {**params, "rerun_reserve": RERUN_RESERVE, "weekend_target_hours": WEEKEND_TARGET_HOURS},
    }


# ------------------------------------------------------------------------------------------ stand-in cutoff

_META_SESSIONS: dict[str, tuple[str, ...]] = {}


def chunk_key(paths: Sequence[Path], k: int) -> ChunkKey:
    key = str(paths[k])
    if key not in _META_SESSIONS:
        _META_SESSIONS[key] = tuple(read_meta(paths[k])["sessions"])
    s = _META_SESSIONS[key]
    return ChunkKey(s[0], s)


def make_context(args: argparse.Namespace, kernel: Kernel, data_version: str) -> CacheContext:
    return CacheContext(data_version=data_version, universe_version="static", execution_model=f"account:{kernel.name}",
                        account_settings=account_hash(account_cfg()), code_version="e1-bench")


def score_j(r: np.ndarray, w: np.ndarray) -> np.ndarray:
    """J = sum(w*r) - 0.5*sqrt(sum(w*min(r,0)^2)) for each row of ``r`` (configs x sessions)."""
    return r @ w - 0.5 * np.sqrt(np.minimum(r, 0.0) ** 2 @ w)


def ess(w: np.ndarray) -> float:
    return float(1.0 / np.sum(w * w))


def _bisect_param(make_w: Callable[[float], np.ndarray], target: float, lo: float, hi: float) -> float:
    """Log-scale bisection for the half-life / bandwidth whose weights have ESS ~ ``target`` (ESS grows with it)."""
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if ess(make_w(mid)) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def synthetic_descriptors(n_sessions: int, seed: int) -> np.ndarray:
    """Synthetic robust-scaled market descriptors (sessions x 4); the last row is the 'current' state."""
    x = np.random.default_rng(seed).standard_normal((n_sessions, 4))
    med = np.median(x, axis=0)
    iqr = np.subtract(*np.percentile(x, [75, 25], axis=0)) / 1.349
    return (x - med) / np.where(iqr > 0, iqr, 1.0)


def weight_schemes(T: int, desc: np.ndarray) -> dict[str, dict[str, Any]]:
    """Uniform / recency / similarity weights over T sessions, each mixed 80/20 with uniform, ESS ~60% of T."""
    uni = np.full(T, 1.0 / T)
    target = ESS_TARGET * T
    age = np.arange(T - 1, -1, -1, dtype=np.float64)
    d2 = np.sum((desc - desc[-1]) ** 2, axis=1)

    def mix(w: np.ndarray) -> np.ndarray:
        w = w / w.sum()
        return (1 - UNIFORM_MIX) * w + UNIFORM_MIX * uni

    rec = lambda hl: mix(2.0 ** (-age / hl))  # noqa: E731
    sim = lambda bw: mix(np.exp(-d2 / (2 * bw * bw)))  # noqa: E731
    hl = _bisect_param(rec, target, 0.1, 1e5)
    bw = _bisect_param(sim, target, 0.01, 1e3)
    return {"uniform": {"w": uni, "param": None, "ess": ess(uni)},
            "recency": {"w": rec(hl), "param": hl, "ess": ess(rec(hl))},
            "similarity": {"w": sim(bw), "param": bw, "ess": ess(sim(bw))}}


def stand_in_cutoff(runner: Runner, cache: EvalCache, ctx: CacheContext, paths: Sequence[Path], cfgs: Sequence[Config],
                    weeks: Sequence[int], params: dict[str, Any], seed: int) -> dict:
    """One stand-in calibration cutoff over history chunks ``weeks`` (the cutoff is the next chunk's first session).

    Stand-ins: random sample for D3, closed-form ESS bisection for D2, top-J finalists for D5, and a replay of the
    most recent ``validation_sessions`` sessions (not cached) to pick the final config per policy.
    """
    n_rep = max(1, round(len(cfgs) * float(params["search_replay_fraction"])))
    cfgs = list(cfgs[:n_rep])
    ids = [config_id(c) for c in cfgs]
    keys = [chunk_key(paths, w) for w in weeks]
    nxt = weeks[-1] + 1
    cutoff = chunk_key(paths, nxt).week_start if nxt < len(paths) else \
        str((pd.Timestamp(keys[-1].end) + pd.Timedelta(days=1)).date())
    by_key = {k: w for k, w in zip(keys, weeks, strict=True)}
    s0 = cache.stats()  # counters accumulate across cutoffs; this cutoff reports deltas
    io_s = replay_s = prepare_s = 0.0
    n_prepares = 0

    # (b) replay what the cache does not hold
    t = time.perf_counter()
    arrays: dict[int, np.ndarray] = {}
    need: dict[int, list[int]] = {}
    for i, cid in enumerate(ids):
        r, miss = cache.get_window(ctx, cid, keys, cutoff)
        if r is not None:
            arrays[i] = r
        for m in miss:
            need.setdefault(by_key[m], []).append(i)
    io_s += time.perf_counter() - t
    st = cache.stats()
    lh, lm = st["hits"] - s0["hits"], st["misses"] - s0["misses"]
    for w, idxs in need.items():
        tasks = runner.slices([w], [cfgs[i] for i in idxs])
        outs, dt = runner.run(tasks)
        replay_s += dt
        prepare_s += runner.last_prepare_s
        n_prepares += runner.last_prepares
        pos = iter(idxs)
        items = []
        for o in outs:
            for (dr, nt), (rej, amb, unr) in zip(o["results"], o["counters"], strict=True):
                items.append((ctx, ids[next(pos)], chunk_key(paths, w), ChunkValue(dr, nt, rej, amb, unr)))
        t = time.perf_counter()
        cache.put_many(items)
        io_s += time.perf_counter() - t
    t = time.perf_counter()
    for i in {i for idxs in need.values() for i in idxs}:
        arrays[i], miss = cache.get_window(ctx, ids[i], keys, cutoff)
        assert not miss
    io_s += time.perf_counter() - t
    R = np.vstack([arrays[i] for i in range(len(cfgs))])
    T = R.shape[1]

    # (c)-(e) weights, score, top finalists per policy
    t = time.perf_counter()
    schemes = weight_schemes(T, synthetic_descriptors(T, seed))
    nf = min(int(params["finalists"]), len(cfgs))
    top: dict[str, list[int]] = {}
    jsum = hashlib.sha256()
    for name in POLICIES:
        j = score_j(R, schemes[name]["w"])
        top[name] = [int(i) for i in np.argsort(-j, kind="stable")[:nf]]
        jsum.update(j.tobytes())
    weights_s = time.perf_counter() - t

    # (f) validation replay of the most recent sessions (never from the cache)
    t = time.perf_counter()
    val_prep_s = 0.0
    vs = int(params["validation_sessions"])
    vweeks = list(weeks)[-min(len(weeks), math.ceil(vs / SESSIONS_PER_WEEK)):]
    fin = sorted({i for v in top.values() for i in v})
    vret: dict[int, list[np.ndarray]] = {i: [] for i in fin}
    for w in vweeks:
        tasks = runner.slices([w], [cfgs[i] for i in fin])
        outs, _ = runner.run(tasks)
        prepare_s += runner.last_prepare_s
        n_prepares += runner.last_prepares
        val_prep_s += runner.last_prepare_s
        pos = iter(fin)
        for o in outs:
            for dr, _ in o["results"]:
                vret[next(pos)].append(dr)
    vmat = np.vstack([np.concatenate(vret[i])[-vs:] for i in fin])
    vj = dict(zip(fin, score_j(vmat, np.full(vmat.shape[1], 1.0 / vmat.shape[1])), strict=True))
    chosen = {name: ids[max(top[name], key=lambda i: (vj[i], -i))] for name in POLICIES}
    validation_s = max(time.perf_counter() - t - val_prep_s, 0.0)  # prepare is its own stage

    n_chunks = len(cfgs) * len(weeks)
    new = sum(len(v) for v in need.values())
    final = cache.stats()
    return {
        "candidates": len(cfgs), "window_weeks": len(weeks), "sessions": T, "cutoff": cutoff,
        "new_chunks": new, "new_chunks_per_config": round(new / len(cfgs), 3),
        "lookup_hits": lh, "lookup_misses": lm, "lookup_hit_rate": round(lh / (lh + lm), 4) if lh + lm else 0.0,
        "cache": final, "chunks_total": n_chunks,
        "replay_s": round(replay_s, 4), "prepare_s": round(prepare_s, 4), "prepares": n_prepares,
        "weights_score_s": round(weights_s, 4),
        "validation_s": round(validation_s, 4), "cache_io_s": round(io_s, 4),
        "validation_replays": len(fin) * len(vweeks),
        "ess": {k: round(v["ess"] / T, 3) for k, v in schemes.items()},
        "weight_param": {k: v["param"] for k, v in schemes.items() if v["param"] is not None},
        "finalists": {k: [ids[i] for i in v] for k, v in top.items()}, "chosen": chosen,
        "digest": hashlib.sha256((jsum.hexdigest() + json.dumps(chosen, sort_keys=True)).encode()).hexdigest()[:16],
    }


# ------------------------------------------------------------------------------------------ steps

def step1(root: Path, kernel: Kernel, seed: int, warmup: int, n_cands: int = 8) -> dict:
    pw = prefix_weeks(warmup)
    paths, _ = make_panel(root / "s1", 1, pw + 1, seed)
    k = len(paths) - 1
    cfgs = sample_configs(n_cands, seed)
    outs = []
    for _ in range(2):  # second run starts from fresh caches
        with Runner(paths, kernel, 1, "serial", warmup) as r:
            o, _ = r.run([(k, tuple(cfgs))])
        outs.append(o[0]["results"])
    same = all(a[0].tobytes() == b[0].tobytes() and a[1] == b[1] for a, b in zip(*outs, strict=True))
    if not same:
        raise AssertionError("account replay is not byte-identical on rerun")
    return {"name": "1 one stock, few sessions (correctness)", "candidates": len(cfgs), "deterministic": True,
            "trades": int(sum(nt for _, nt in outs[0])), "sessions_returned": int(len(outs[0][0][0]))}


def step2(root: Path, kernel: Kernel, seed: int, n_cands: int, warmup: int, n_session_weeks: int) -> dict:
    n, pw = 30, prefix_weeks(warmup)
    n_weeks = pw + n_session_weeks  # default 4 measured weeks = 20 sessions
    paths, build_s = make_panel(root / "s2", n, n_weeks, seed)
    nbytes = dir_bytes(paths)
    t = time.perf_counter()
    for p in paths:  # full (non-mmap) read of every array = raw npy read throughput (OS page cache is warm)
        for f in Path(p).glob("*.npy"):
            np.load(f)
    read_s = time.perf_counter() - t
    t = time.perf_counter()
    for p in paths:
        open_panel_chunk(p)
    mmap_open_s = time.perf_counter() - t
    cfgs = sample_configs(n_cands, seed)
    weeks = list(range(pw, n_weeks))
    with Runner(paths, kernel, 1, "serial", warmup) as r:
        store: WeekStore = r.ctx["store"]
        store.keep = n_weeks  # keep every week's cache so the warm pass hits
        cold = run_pass(r, weeks, cfgs)
        cold_kinds = {k: list(v) for k, v in store.hits_by_kind().items()}
        warm = run_pass(r, weeks, cfgs)
        warm_kinds = {k: list(v) for k, v in store.hits_by_kind().items()}
        build_week_s = store.build_s
    return {
        "name": "2 30 stocks x 20 sessions (load + indicator profile)", "symbols": n, "sessions": len(weeks) * 5,
        "panel_build_s": round(build_s, 3), "disk_mb": round(nbytes / 1e6, 2),
        "npy_read_mb_s": round(nbytes / 1e6 / read_s, 1) if read_s else None,
        "mmap_open_s": round(mmap_open_s, 4), "week_panel_with_prefix_build_s": round(build_week_s, 3),
        "indicator_hits_misses_cold_pass": cold_kinds, "indicator_hits_misses_after_warm_pass": warm_kinds,
        "replay_cold": cold, "replay_warm": warm,
        "deterministic_cold_vs_warm": cold["digest"] == warm["digest"],
    }


def _stage_row(r: dict) -> dict:
    keys = ("replay_s", "prepare_s", "prepares", "weights_score_s", "validation_s", "cache_io_s", "new_chunks",
            "new_chunks_per_config", "lookup_hit_rate", "chunks_total", "validation_replays", "digest")
    return {k: r[k] for k in keys}


def step3(paths: Sequence[Path], kernel: Kernel, args: argparse.Namespace, n_symbols: int, root: Path,
          data_version: str) -> dict:
    """Stand-in cutoff on an early and a late history window: cold cache, then warm (full reuse, same answer)."""
    n_chunks = len(paths)
    W = args.window_weeks
    cfgs = sample_configs(args.calib_candidates, args.seed)
    pw = prefix_weeks(args.warmup)
    windows = {"early": list(range(pw, pw + W)), "late": list(range(n_chunks - 1 - W, n_chunks - 1))}
    pool = choose_pool(kernel, args.calib_workers, args.pool)
    ctx = make_context(args, kernel, data_version)
    cells: dict[str, Any] = {}
    for label, weeks in windows.items():
        cache = EvalCache(root / f"d6cache_s3_{label}")
        with Runner(paths, kernel, args.calib_workers, pool, args.warmup) as r, RssMonitor() as mon:
            cold = stand_in_cutoff(r, cache, ctx, paths, cfgs, weeks, args.params, args.seed)
            warm = stand_in_cutoff(r, cache, ctx, paths, cfgs, weeks, args.params, args.seed)
        n = cold["candidates"]
        cells[label] = {"weeks": [weeks[0], weeks[-1]], "cold": cold, "warm": warm,
                        "s_per_candidate_window_cold": cold["replay_s"] / n,
                        "cache_stats": cache.stats(),
                        "deterministic_cold_vs_warm": cold["digest"] == warm["digest"] or pool == "process",
                        "rss": rss_report(mon, args.calib_workers, pool)}
        cache.close()
    return {"name": f"3 stand-in calibration cutoff N={n_symbols}, {W}-week windows, {len(cfgs)} sampled configs",
            "label": LABEL, "pool": pool, "workers": args.calib_workers, "symbols": n_symbols, "windows": cells}


def step4(paths: Sequence[Path], kernel: Kernel, args: argparse.Namespace, root: Path, data_version: str) -> dict:
    """Consecutive weekly cutoffs (history window slides one week) over one real EvalCache."""
    W = args.window_weeks_step4
    cfgs = sample_configs(args.cycle_candidates, args.seed + 1)
    cache = EvalCache(root / "d6cache_s4")
    pool = choose_pool(kernel, args.calib_workers, args.pool)
    ctx = make_context(args, kernel, data_version)
    cycles = []
    pw = prefix_weeks(args.warmup)
    with Runner(paths, kernel, args.calib_workers, pool, args.warmup) as r:
        for c in range(args.cycles):
            weeks = list(range(pw + c, pw + c + W))
            res = stand_in_cutoff(r, cache, ctx, paths, cfgs, weeks, args.params, args.seed)
            res["cycle"] = c
            cycles.append(res)
    out = {"name": "4 consecutive weekly cutoffs (stand-in selection, week-chunk cache)", "label": LABEL, "pool": pool,
           "candidates": cycles[0]["candidates"], "window_weeks": W, "cache_stats": cache.stats(),
           "cycles": [{**_stage_row(c), "cycle": c["cycle"], "cutoff": c["cutoff"],
                       "cache_hits": c["lookup_hits"], "cache_misses": c["lookup_misses"],
                       "chosen": c["chosen"]} for c in cycles]}
    cache.close()
    return out


def measured_inputs(s3: dict, s4: dict) -> dict[str, float]:
    """Stand-in cost inputs for the projection: late-window cold/warm stages and step-4 steady-state new chunks."""
    cold, warm = s3["windows"]["late"]["cold"], s3["windows"]["late"]["warm"]
    n, W = cold["candidates"], cold["window_weeks"]
    P = len(POLICIES)
    later = [c for c in s4["cycles"] if c["cycle"] > 0] or s4["cycles"]
    return {
        "new_chunks_per_week": float(np.mean([c["new_chunks_per_config"] for c in later])),
        "score_s_per_cw": cold["weights_score_s"] / (P * n * W),
        "io_s_per_chunk": warm["cache_io_s"] / (n * W),
        "prepare_s_per_chunk": cold["prepare_s"] / max(cold["prepares"], 1),
        "replay_s_per_chunk_step3_cold": cold["replay_s"] / max(cold["new_chunks"], 1),
    }


def matrix_cell(n: int, years: float, args: argparse.Namespace, kernel: Kernel, root: Path) -> dict:
    n_window = max(round(years * 52), 1)
    pw = prefix_weeks(args.warmup)
    n_weeks_total = n_window + pw
    cell: dict[str, Any] = {"n": n, "years": years, "window_weeks": n_window}
    free = shutil.disk_usage(root).free
    # panel disk is shared by all thread counts; gate each thread count on RAM, the cell on disk
    est0 = estimate_cell(n, years, 1, "serial")
    why = skip_reason({**est0, "est_ram_bytes": 0}, args.ram_budget_gb, args.disk_budget_gb, free)
    cell["estimate"] = est0
    if why:
        cell["skipped"] = why
        return cell
    paths, build_s = make_panel(root / f"m{n}_{years}", n, n_weeks_total, args.seed)
    cell["build_s"] = round(build_s, 2)
    cell["disk_bytes"] = dir_bytes(paths)
    cell["panel_bytes"] = cell["disk_bytes"]  # chunks are plain npy: in-RAM size equals on-disk size
    cell["week_chunk_bytes"] = cell["disk_bytes"] // n_weeks_total
    sample_w = min(args.matrix_weeks, n_window)
    weeks = list(range(pw, pw + sample_w))
    cfgs = sample_configs(args.matrix_candidates, args.seed)
    cell["sample"] = {"candidates": len(cfgs), "weeks": sample_w}
    cell["threads"] = {}
    digests = set()
    for th in args.threads:
        pool = choose_pool(kernel, th, args.pool)
        est = estimate_cell(n, years, th, pool)
        why = skip_reason(est, args.ram_budget_gb, args.disk_budget_gb, free)
        if why:
            cell["threads"][str(th)] = {"pool": pool, "skipped": why, "est_ram_bytes": est["est_ram_bytes"]}
            continue
        with Runner(paths, kernel, th, pool, args.warmup) as r, RssMonitor() as mon:
            st = run_pass(r, weeks, cfgs)
        digests.add(st["digest"])
        st.update(pool=pool, rss=rss_report(mon, th, pool), est_ram_bytes=est["est_ram_bytes"],
                  s_per_candidate_window=st["s_per_candidate_week"] * n_window)
        cell["threads"][str(th)] = st
    cell["identical_results_across_threads"] = len(digests) <= 1
    ran = {t: v for t, v in cell["threads"].items() if "skipped" not in v}
    if ran:
        best = min(ran, key=lambda t: ran[t]["s_per_candidate_week"])
        cell["best_threads"] = int(best)
        meas = {**(getattr(args, "measured", None) or {}),
                "prepare_s_per_chunk": ran[best]["prepare_s_per_chunk"]}  # cell's own N: prepare scales with N
        cell["projection"] = project(ran[best]["s_per_candidate_week"], window_weeks=n_window, params=args.params,
                                       measured=meas)
    if not args.keep_panels:
        shutil.rmtree(root / f"m{n}_{years}", ignore_errors=True)
    return cell


# ------------------------------------------------------------------------------------------ report

def _fmt_ms(v: float) -> str:
    return f"{v * 1e3:.1f}"


def render_markdown(result: dict) -> str:
    L = [f"# E1 benchmark: {LABEL}", "",
         "Real account engine, signal masks and panel loader; selection is a stand-in.", ""]
    meta = result["meta"]
    L += [f"- kernel: `{meta['kernel']}`; matrix pool rule: {meta['pool_rule']}; smoke: {meta['smoke']}",
          f"- budgets: RAM {meta['ram_budget_gb']} GB, disk {meta['disk_budget_gb']} GB; reference equity "
          f"{REFERENCE_EQUITY:.0f}; panel: {meta['panel_source']}",
          f"- machine: {result['profile']['cpu']}, {result['profile']['cores_logical']} threads, "
          f"{result['profile']['ram_total_gb']} GB RAM", ""]
    s1, s2, s3, s4 = (result["steps"].get(k) for k in ("1", "2", "3", "4"))
    if s1:
        L += [f"**Step 1** deterministic rerun: {s1['deterministic']} ({s1['candidates']} candidates, "
              f"{s1['trades']} trades)", ""]
    if s2:
        c, w = s2["replay_cold"], s2["replay_warm"]
        L += [f"**Step 2** 30 x {s2['sessions']} sessions: build {s2['panel_build_s']} s, disk {s2['disk_mb']} MB, "
              f"npy read {s2['npy_read_mb_s']} MB/s, mmap open {s2['mmap_open_s']} s; replay cold "
              f"{_fmt_ms(c['s_per_candidate_week'])} / warm {_fmt_ms(w['s_per_candidate_week'])} ms per "
              f"candidate-week; indicator-cache hit rate cold pass {c['cache_hit_rate']}, warm pass "
              f"{w['cache_hit_rate']}; mask CPU cold {c['mask_cpu_s']} s vs warm {w['mask_cpu_s']} s", ""]
    if s3:
        L += [f"## {s3['name']} ({s3['workers']} worker(s), pool {s3['pool']}): {LABEL}", "",
              "| window | run | replay s | prepare s | weights+score s | validation s | cache IO s | "
              "new chunks (per config) | lookup hit rate | peak RAM MB |", "|---|---|---|---|---|---|---|---|---|---|"]
        for lab, v in s3["windows"].items():
            for run in ("cold", "warm"):
                x = v[run]
                L.append(f"| {lab} | {run} | {x['replay_s']} | {x['prepare_s']} | {x['weights_score_s']} | "
                         f"{x['validation_s']} | "
                         f"{x['cache_io_s']} | {x['new_chunks']} ({x['new_chunks_per_config']}) | "
                         f"{x['lookup_hit_rate']} | {v['rss']['peak_total_mb']} |")
        L += ["", "Cache stats after step 3: " + "; ".join(
            f"{lab}: {json.dumps({k: x for k, x in v['cache_stats'].items() if k != 'new_chunks_per_call'})}"
            for lab, v in s3["windows"].items()), ""]
    if s4:
        L += [f"## {s4['name']}: {LABEL}", "",
              "| cycle | cutoff | new chunks | new/config | hit rate | replay s | prepare s | weights+score s | "
              "validation s | cache IO s |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {c['cycle']} | {c['cutoff']} | {c['new_chunks']} | {c['new_chunks_per_config']} | "
              f"{c['lookup_hit_rate']:.1%} | {c['replay_s']} | {c['prepare_s']} | {c['weights_score_s']} | "
              f"{c['validation_s']} | "
              f"{c['cache_io_s']} |" for c in s4["cycles"]]
        st = s4["cache_stats"]
        L += ["", f"Cache totals: hits {st['hits']}, misses {st['misses']}, entries {st['entries']}, "
                  f"new chunks per put call {st['new_chunks_per_call']}", ""]
    cells = result.get("matrix", [])
    if cells:
        ths = sorted({int(t) for c in cells for t in c.get("threads", {})})
        L += ["## Scale matrix, " + LABEL + " (seconds per candidate-window; window = full history, "
              "extrapolated from a sample)", "",
              "| N | years | build s | panel GB | " + " | ".join(f"{t}T s/cw (RAM total/worker MB)" for t in ths)
              + " | full run h cache / no cache | weekend h cache / no cache |",
              "|---|---|---|---|" + "---|" * len(ths) + "---|---|"]
        for c in cells:
            if "skipped" in c:
                L.append(f"| {c['n']} | {c['years']} | SKIPPED: {c['skipped']} |" + " |" * (len(ths) + 3))
                continue
            cols = []
            for t in ths:
                v = c["threads"].get(str(t))
                if v is None:
                    cols.append("-")
                elif "skipped" in v:
                    cols.append(f"skip: {v['skipped']}")
                else:
                    cols.append(f"{v['s_per_candidate_window']:.2f} ({v['rss']['peak_total_mb']}/"
                                f"{v['rss']['peak_per_worker_mb']}, {v['pool']})")
            p = c.get("projection")
            proj = (f"{p['with_cache']['full_run_hours_2x_reserve']} / "
                    f"{p['without_cache']['full_run_hours_2x_reserve']}"
                    if p else "-")
            wk = (f"{p['with_cache']['weekend_job_hours']} / {p['without_cache']['weekend_job_hours']}" if p else "-")
            L.append(f"| {c['n']} | {c['years']} | {c['build_s']} | {c['panel_bytes'] / 1e9:.2f} | "
                     + " | ".join(cols) + f" | {proj} | {wk} |")
        L += ["", f"Projection parameters: `{json.dumps(result['params'])}`; 2x rerun reserve; 24 h weekend target. "
                  "With cache: first cutoff replays whole windows, later cutoffs one new chunk per carried-over "
                  "candidate (D6), at the measured new chunks per week; validation replays, weights+score and "
                  "prepare_panel (once per chunk) are added per cutoff. Rates use the fastest measured thread count "
                  "per cell.", ""]
    return "\n".join(L)


def parse_list(s: str, typ: Callable[[str], Any]) -> list[Any]:
    return [typ(x) for x in s.split(",") if x.strip()]


def load_params(raw: str | None) -> dict[str, Any]:
    params = dict(DEFAULT_PARAMS)
    if raw:
        text = Path(raw).read_text(encoding="utf-8") if Path(raw).is_file() else raw
        params.update(json.loads(text))
    return params


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--kernel", choices=["python", "fast"], default="python")
    ap.add_argument("--pool", choices=["auto", "thread", "process"], default="auto",
                    help="auto: threads if the kernel releases the GIL, else processes over memmapped panels")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes; completes in well under 2 minutes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-list", default="300,500,1000")
    ap.add_argument("--years-list", default="2,5,10")
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument("--matrix-candidates", type=int, default=32)
    ap.add_argument("--matrix-weeks", type=int, default=4, help="sampled weeks per matrix cell (extrapolated)")
    ap.add_argument("--calib-n", type=int, default=300, help="N for step 3-4 (synthetic panel)")
    ap.add_argument("--window-weeks", type=int, default=52, help="step 3 history window length in weeks")
    ap.add_argument("--calib-candidates", type=int, default=256)
    ap.add_argument("--calib-workers", type=int, default=1)
    ap.add_argument("--window-weeks-step4", type=int, default=26)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--cycle-candidates", type=int, default=256)
    ap.add_argument("--step2-candidates", type=int, default=64)
    ap.add_argument("--step2-weeks", type=int, default=4, help="measured weeks in step 2 (4 = 20 sessions)")
    ap.add_argument("--step1-candidates", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=WARMUP_SESSIONS, help="history-prefix sessions per week chunk")
    ap.add_argument("--ram-budget-gb", type=float, default=11.0)
    ap.add_argument("--disk-budget-gb", type=float, default=30.0)
    ap.add_argument("--params-json", default=None, help="JSON file or inline JSON overriding projection params")
    ap.add_argument("--panel-dir", type=Path, default=None, help="existing real chunk root for steps 3-4")
    ap.add_argument("--skip-matrix", action="store_true")
    ap.add_argument("--keep-panels", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=None, help="scratch for generated panels (default: temp)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    return ap


def apply_smoke(args: argparse.Namespace) -> None:
    args.n_list, args.years_list, args.threads = "12", "0.05", "1,2"
    args.matrix_candidates, args.matrix_weeks = 4, 1
    args.calib_n, args.window_weeks, args.calib_candidates = 12, 1, 4
    args.window_weeks_step4, args.cycles, args.cycle_candidates = 2, 3, 4
    args.step2_candidates, args.step2_weeks, args.step1_candidates, args.warmup = 4, 1, 2, 5
    args.params = {**args.params, "weeks": 4, "budget": 16, "finalists": 2, "validation_sessions": 10}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.params = load_params(args.params_json)
    if args.smoke:
        apply_smoke(args)
    args.threads = parse_list(args.threads, int) if isinstance(args.threads, str) else args.threads
    kernel = resolve_kernel(args.kernel)
    t_start = time.perf_counter()
    tmp = tempfile.TemporaryDirectory(prefix="e1bench_", dir=args.work_dir) if not args.work_dir else None
    root = Path(tmp.name) if tmp else Path(args.work_dir)
    root.mkdir(parents=True, exist_ok=True)
    try:
        steps: dict[str, Any] = {"1": step1(root, kernel, args.seed, args.warmup, args.step1_candidates),
                                 "2": step2(root, kernel, args.seed, args.step2_candidates, args.warmup,
                                            args.step2_weeks)}
        if args.panel_dir:
            paths = list_chunks(args.panel_dir)
            n_sym = read_meta(paths[0])["n_symbols"]
            source = f"real chunks at {args.panel_dir}"
        else:
            n_weeks = prefix_weeks(args.warmup) + 2 * args.window_weeks + max(args.cycles, 1) + args.window_weeks_step4
            paths, _ = make_panel(root / "calib", args.calib_n, n_weeks, args.seed)
            n_sym, source = args.calib_n, "synthetic (generate_synthetic_panel)"
        data_version = f"{source}:N{n_sym}:seed{args.seed}"
        steps["3"] = step3(paths, kernel, args, n_sym, root, data_version)
        steps["4"] = step4(paths, kernel, args, root, data_version)
        args.measured = measured_inputs(steps["3"], steps["4"])
        matrix: list[dict] = []
        if not args.skip_matrix:
            for n in parse_list(args.n_list, int):
                for years in parse_list(args.years_list, float):
                    matrix.append(matrix_cell(n, years, args, kernel, root))
        result = {
            "meta": {"kernel": kernel.name, "kernel_releases_gil": kernel.releases_gil, "smoke": args.smoke,
                     "pool_rule": "threads (kernel releases GIL)" if kernel.releases_gil
                     else "processes with panels memmapped read-only (kernel holds the GIL)",
                     "ram_budget_gb": args.ram_budget_gb, "disk_budget_gb": args.disk_budget_gb,
                     "panel_source": source, "total_wall_s": round(time.perf_counter() - t_start, 1)},
            "label": LABEL, "measured": args.measured, "profile": machine_profile(root), "params": args.params,
            "steps": steps, "matrix": matrix,
        }
    finally:
        if tmp:
            tmp.cleanup()
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "bench_smoke" if args.smoke else "bench"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    md = render_markdown(result)
    (args.out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
