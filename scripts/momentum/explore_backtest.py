"""EXPLORATORY backtest of the breakout strategy on the old raw 1-minute store.

NOT part of RM9's frozen protocol and not evidence for it. Differences from RM9, all disclosed in the report:
raw (unadjusted) bars with a split-jump screen, symbols = whatever the old store holds (survivorship bias),
a small pre-declared config set, a fixed bps cost sweep instead of the sampled-cost contract, and weekly
account resets whose daily returns are chained.

Phases (run in order, each resumable):
  build  - raw weekly panel chunks from the DataStore into --work/raw
  clean  - sanitize bars, point-in-time liquidity eligibility, split screen; rewrites chunks in place
  run    - replay the configs x costs on every week chunk (the engine's fast kernel)
  report - dev / holdout metrics, JSON + Markdown

Put --work on node-local disk (the chunks are memory-mapped; Lustre gave SIGBUS for RM9).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402  (sibling module: WeekStore, account_cfg)

from shpe_research.data.calendar import get_calendar  # noqa: E402
from shpe_research.data.panel import build_from_store, list_chunks, read_meta  # noqa: E402
from shpe_research.data.panel_clean import (  # noqa: E402
    liquidity_eligibility,
    sanitize_bars,
    session_daily,
    session_starts,
    split_exclusion,
)
from shpe_research.data.store import BarUnit, DataStore, periods_for  # noqa: E402
from shpe_research.strategies.momentum.breakout.grid import DEFAULT_DOMAIN, Config, config_id, is_valid  # noqa: E402
from shpe_research.strategies.momentum.breakout.signals import signal_mask  # noqa: E402
from shpe_research.trade.account_fast import simulate_account_fast  # noqa: E402

START, END = "2020-09-01", "2025-10-31"
HOLDOUT_START = "2023-07-03"  # evaluated once, after the configs and costs were fixed
COSTS_BPS = (0.0, 2.0, 5.0, 10.0)  # 0 = theoretical upper bound
SKIP_WEEKS = 12  # indicator + liquidity history (no trading is possible before ~45 sessions anyway)

# Pre-declared before any result was seen: mid-grid values of the Appendix A domain, breakout always on.
CONFIGS: dict[str, Config] = {
    "breakout+ema": Config.make("v1", ["breakout", "ema"], {
        "breakout.n": 20, "breakout.b": 0.10, "ema.fast": 8, "ema.slow": 35, "ema.d": 0.10}),
    "breakout+rvol": Config.make("v1", ["breakout", "rvol"], {
        "breakout.n": 20, "breakout.b": 0.10, "rvol.w": 5, "rvol.v": 1.5}),
    "breakout+vwap": Config.make("v1", ["breakout", "vwap"], {
        "breakout.n": 20, "breakout.b": 0.10, "vwap.e": 2}),
    "breakout+ema+rvol": Config.make("v1", ["breakout", "ema", "rvol"], {
        "breakout.n": 20, "breakout.b": 0.10, "ema.fast": 8, "ema.slow": 35, "ema.d": 0.10,
        "rvol.w": 5, "rvol.v": 1.5}),
}
FIELDS = ("open", "high", "low", "close", "volume")


# ---------------------------------------------------------------- build

def pick_symbols(store: DataStore, start: str, end: str, limit: int | None) -> list[str]:
    """Symbols whose every monthly unit over start..end is present, complete and on disk."""
    periods = periods_for("1Min", start, end)
    by_sym: dict[str, set[str]] = {}
    for key, entry in store.bars_manifest.items():
        if "feed=sip/timeframe=1Min/adjustment=raw/" not in key or not entry.get("complete"):
            continue
        sym = key.split("/symbol=")[1].split("/")[0]
        period = key.split("/period=")[1]
        by_sym.setdefault(sym, set()).add(period)
    ok = sorted(s for s, p in by_sym.items() if set(periods) <= p)
    return ok[:limit] if limit else ok


def make_store_view(old_root: Path, view_root: Path) -> Path:
    """DataStore-readable view of the old store: symlinked bars plus a manifest.json from its SQLite manifest.

    The old store is only read. Its parquet layout matches DataStore; only the manifest format differs.
    """
    bars = view_root / "bars"
    bars.mkdir(parents=True, exist_ok=True)
    link = bars / "feed=sip"
    if not link.exists():
        os.symlink(old_root / "bars" / "feed=sip", link, target_is_directory=True)
    db = sqlite3.connect(f"file:{old_root / 'archive_manifest.sqlite'}?mode=ro", uri=True)
    units = {}
    for feed, tf, adj, sym, period, file, rows, ws, we, complete in db.execute(
        "select feed,timeframe,adjustment,symbol,period,file,rows,win_start,win_end,complete from units"
    ):
        # Filtered here, not in SQL: a WHERE clause on this file crashed the process with SIGBUS on HPG.
        if (feed, tf, adj) != ("sip", "1Min", "raw"):
            continue
        key = BarUnit(feed, tf, adj, sym, period).key
        units[key] = {"file": file, "rows": rows, "start": ws, "end": we, "complete": bool(complete)}
    (bars / "manifest.json").write_text(json.dumps({"units": units}))
    return view_root


def phase_build(args: argparse.Namespace) -> None:
    store = DataStore(make_store_view(Path(args.store), Path(args.work) / "store-view"))
    symbols = pick_symbols(store, START, END, args.limit)
    print(f"[build] {len(symbols)} symbols with full coverage {START}..{END}", flush=True)
    if not symbols:
        raise SystemExit("no symbols with full coverage")
    raw = Path(args.work) / "raw"
    paths = build_from_store(store, raw, symbols, START, END)
    (Path(args.work) / "symbols.json").write_text(json.dumps(symbols))
    print(f"[build] {len(paths)} week chunks in {raw}", flush=True)


# ---------------------------------------------------------------- clean

def _chunks(work: Path) -> list[Path]:
    return list_chunks(work / "raw")


def phase_clean(args: argparse.Namespace) -> None:
    work = Path(args.work)
    chunks = _chunks(work)
    lasts, dollars, ses_len, dropped = [], [], [], 0
    for p in chunks:  # pass 1: sanitize in place, collect per-session daily stats
        arr = {f: np.load(p / f"{f}.npy") for f in FIELDS}
        sidx = np.load(p / "session_index.npy")
        o, h, lo, c, v, d = sanitize_bars(*(arr[f] for f in FIELDS))
        dropped += d
        for f, a in zip(FIELDS, (o, h, lo, c, v), strict=True):
            np.save(p / f"{f}.npy", a)
        last, dv = session_daily(c, v, sidx)
        lasts.append(last)
        dollars.append(dv)
        ses_len.append(last.shape[1])
    last_close, dollar_vol = np.concatenate(lasts, axis=1), np.concatenate(dollars, axis=1)
    elig = liquidity_eligibility(last_close, dollar_vol)
    split = split_exclusion(last_close)
    keep = elig & ~split
    off = 0
    for p, n in zip(chunks, ses_len, strict=True):  # pass 2: eligible = traded-that-session & liquid & not split
        sidx = np.load(p / "session_index.npy")
        _, local = session_starts(sidx)
        has_bar = np.load(p / "eligible.npy")
        np.save(p / "eligible.npy", np.ascontiguousarray(has_bar & keep[:, off:off + n][:, local]))
        off += n
    stats = {
        "chunks": len(chunks), "symbols": int(last_close.shape[0]), "sessions": int(last_close.shape[1]),
        "bars_dropped": dropped,
        "mean_eligible_symbols_per_session": float(keep.sum(axis=0).mean()),
        "mean_split_flagged_symbols_per_session": float(split.sum(axis=0).mean()),
        "symbol_sessions_split_flagged": int(split.sum()),
    }
    (work / "clean_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[clean] {stats}", flush=True)


# ---------------------------------------------------------------- run

def week_task(store: bench.WeekStore, k: int, acct) -> dict:
    panel, warm, cache = store.get(k)
    prep = store.prepared_panel(k, acct)
    out: dict[str, dict[str, list]] = {}
    for name, cfg in CONFIGS.items():
        mask = signal_mask(panel, cfg, cache)
        out[name] = {}
        for bps in COSTS_BPS:
            res = simulate_account_fast(prep, mask, dataclasses.replace(acct, cost_bps=bps), warmup_sessions=warm)
            out[name][str(bps)] = [np.asarray(res.daily_returns, np.float64).tolist(), int(res.summary["trades"])]
    return {"week": k, "sessions": read_meta(store.paths[k])["sessions"], "results": out}


def phase_run(args: argparse.Namespace) -> None:
    work = Path(args.work)
    for name, cfg in CONFIGS.items():
        assert is_valid(cfg, DEFAULT_DOMAIN), name
    paths = _chunks(work)
    acct = bench.account_cfg()
    store = bench.WeekStore([str(p) for p in paths], keep=args.workers + 2)
    weeks = list(range(SKIP_WEEKS, len(paths)))
    t0 = time.perf_counter()
    done: list[dict] = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(lambda k: week_task(store, k, acct), weeks), 1):
            done.append(r)
            if i % 10 == 0 or i == len(weeks):
                print(f"[run] {i}/{len(weeks)} weeks, {time.perf_counter() - t0:.0f}s", flush=True)
    (work / "weekly_results.json").write_text(json.dumps(
        {"configs": {n: config_id(c) for n, c in CONFIGS.items()}, "weeks": done}))


# ---------------------------------------------------------------- report

def metrics(daily: np.ndarray, trades: int) -> dict:
    if len(daily) == 0:
        return {"days": 0}
    eq = np.cumprod(1.0 + daily)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    return {
        "days": int(len(daily)), "trades": int(trades),
        "total_return": float(eq[-1] - 1.0),
        "cagr": float(eq[-1] ** (252.0 / len(daily)) - 1.0),
        "ann_vol": sd * np.sqrt(252.0),
        "sharpe": float(daily.mean() / sd * np.sqrt(252.0)) if sd > 0 else None,
        "max_drawdown": float((eq / peak - 1.0).min()),
        "hit_rate_days": float((daily > 0).mean()),
    }


def phase_report(args: argparse.Namespace) -> None:
    work = Path(args.work)
    data = json.loads((work / "weekly_results.json").read_text())
    clean = json.loads((work / "clean_stats.json").read_text())
    dates = [d for w in data["weeks"] for d in w["sessions"]]
    hold = np.array([pd.Timestamp(d) >= pd.Timestamp(HOLDOUT_START) for d in dates])
    table: dict[str, dict] = {}
    for name in CONFIGS:
        for bps in COSTS_BPS:
            daily = np.concatenate([np.asarray(w["results"][name][str(bps)][0]) for w in data["weeks"]])
            tr = np.array([w["results"][name][str(bps)][1] for w in data["weeks"]])
            if len(daily) != len(dates):
                raise SystemExit(f"{name}/{bps}: {len(daily)} daily returns for {len(dates)} sessions")
            wk_hold = np.array([pd.Timestamp(w["sessions"][0]) >= pd.Timestamp(HOLDOUT_START) for w in data["weeks"]])
            table[f"{name}|{bps:g}"] = {
                "dev": metrics(daily[~hold], int(tr[~wk_hold].sum())),
                "holdout": metrics(daily[hold], int(tr[wk_hold].sum())),
            }
    out = {"label": "EXPLORATORY - not RM9 evidence", "clean": clean, "holdout_start": HOLDOUT_START,
           "configs": data["configs"], "costs_bps": list(COSTS_BPS), "table": table}
    (work / "report.json").write_text(json.dumps(out, indent=2))
    (work / "report.md").write_text(render(out))
    print(render(out), flush=True)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def render(out: dict) -> str:
    lines = [
        "# EXPLORATORY backtest - not RM9 evidence", "",
        "Raw 1-minute bars from the old store, cleaned (bad bars dropped, prior-60-session liquidity filter, "
        "split-jump screen). Symbols are those the store holds today, so survivorship bias is present. "
        "Four configs and four cost levels were fixed before any run; the holdout "
        f"(from {out['holdout_start']}) is read once. Weekly accounts reset; daily returns are chained. "
        "Cost 0 bps is a theoretical upper bound, not an expectation. No benchmark is included.", "",
        f"Data: {out['clean']['symbols']} symbols, {out['clean']['sessions']} sessions, "
        f"{out['clean']['bars_dropped']} bars dropped, "
        f"{out['clean']['mean_eligible_symbols_per_session']:.0f} eligible symbols per session on average.", "",
        "| config | cost bps | period | days | trades | total | CAGR | vol | Sharpe | maxDD |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, v in out["table"].items():
        name, bps = key.split("|")
        for period in ("dev", "holdout"):
            m = v[period]
            if not m.get("days"):
                continue
            sh = "n/a" if m["sharpe"] is None else f"{m['sharpe']:.2f}"
            lines.append(f"| {name} | {bps} | {period} | {m['days']} | {m['trades']} | {_pct(m['total_return'])} | "
                         f"{_pct(m['cagr'])} | {_pct(m['ann_vol'])} | {sh} | {_pct(m['max_drawdown'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["build", "clean", "run", "report", "all"])
    ap.add_argument("--store", required=True, help="DataStore root (old raw 1-min store)")
    ap.add_argument("--work", required=True, help="working dir; use node-local disk")
    ap.add_argument("--limit", type=int, default=None, help="cap symbols (smoke tests)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    Path(args.work).mkdir(parents=True, exist_ok=True)
    get_calendar()  # fail early if the calendar is unavailable
    phases = {"build": phase_build, "clean": phase_clean, "run": phase_run, "report": phase_report}
    for name in (["build", "clean", "run", "report"] if args.phase == "all" else [args.phase]):
        phases[name](args)


if __name__ == "__main__":
    main()
