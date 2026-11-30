from __future__ import annotations

import numpy as np

from shpe_research.data.panel_clean import (
    liquidity_eligibility,
    sanitize_bars,
    session_daily,
    session_starts,
    split_exclusion,
)


def test_sanitize_drops_impossible_bars() -> None:
    o = np.array([[10.0, 10.0, -1.0, 10.0]])
    h = np.array([[11.0, 9.0, 11.0, np.nan]])
    lo = np.array([[9.0, 10.0, 9.0, 9.0]])
    c = np.array([[10.0, 10.0, 10.0, 10.0]])
    v = np.array([[5.0, 5.0, 5.0, -3.0]])
    o2, _, _, c2, v2, dropped = sanitize_bars(o, h, lo, c, v)
    assert dropped == 3  # high<low, negative open, NaN high
    assert np.isfinite(c2[0, 0]) and np.isnan(c2[0, 1:]).all()
    assert v2[0].tolist() == [5.0, 0.0, 0.0, 0.0]
    assert o[0, 2] == -1.0  # input untouched
    assert np.isnan(o2[0, 2])


def test_session_daily_last_close_and_dollars() -> None:
    sidx = np.array([0, 0, 0, 1, 1])
    close = np.array([[1.0, 2.0, np.nan, 4.0, 5.0], [np.nan] * 5])
    vol = np.array([[10.0, 10.0, 10.0, 1.0, 1.0], [0.0] * 5])
    last, dollars = session_daily(close, vol, sidx)
    assert last[0].tolist() == [2.0, 5.0]
    assert np.isnan(last[1]).all()
    assert dollars[0].tolist() == [30.0, 9.0]
    assert (dollars[1] == 0).all()
    starts, local = session_starts(sidx)
    assert starts.tolist() == [0, 3] and local.tolist() == [0, 0, 0, 1, 1]


def test_liquidity_uses_only_prior_sessions() -> None:
    n = 70
    px = np.full((2, n), 20.0)
    dv = np.full((2, n), 20_000_000.0)
    dv[1] = 1_000_000.0  # illiquid symbol
    px[0, 65] = 1.0  # a one-day crash must not affect that same session
    elig = liquidity_eligibility(px, dv)
    assert not elig[0, :45].any()  # not enough history
    assert elig[0, 65] and elig[0, 60]
    assert not elig[1].any()


def test_liquidity_median_threshold_changes_only_after_enough_bad_days() -> None:
    n = 120
    px = np.full((1, n), 20.0)
    dv = np.full((1, n), 20_000_000.0)
    dv[0, 60:] = 1.0  # dollar volume collapses at session 60
    elig = liquidity_eligibility(px, dv)
    assert elig[0, 60]  # still judged on the prior 60 good sessions
    assert not elig[0, 119]  # prior-60 median is now bad


def test_split_exclusion_flags_window_after_jump() -> None:
    px = np.full((2, 40), 100.0)
    px[0, 10:] = 50.0  # 2:1 split on session 10
    px[1, 10:] = 103.0  # ordinary 3% move
    flagged = split_exclusion(px, exclude_sessions=5)
    assert flagged[0, 10:16].all() and not flagged[0, :10].any() and not flagged[0, 16:].any()
    assert not flagged[1].any()
