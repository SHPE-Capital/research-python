"""Point-in-time cleaning for raw (unadjusted) minute panels, for exploratory backtests.

Pure NumPy, no I/O. Every rule uses only information available before the session it gates, except the
split exclusion, which uses the session of the split itself: splits are announced in advance, so
excluding the affected stock from the split date on is not look-ahead.

* ``sanitize_bars``: impossible bars become missing (NaN) instead of being repaired.
* ``session_daily``: per-session last close and dollar volume from the minute arrays.
* ``liquidity_eligibility``: median close and median dollar volume over the *previous* ``lookback`` sessions.
* ``split_exclusion``: raw bars show a split as an overnight price jump by a common ratio; the stock is excluded
  from that session for ``exclude_sessions`` sessions (indicator windows would otherwise straddle the jump).
"""

from __future__ import annotations

import numpy as np

SPLIT_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0)


def sanitize_bars(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Copies with impossible minutes set to NaN (prices) / 0 (volume). Returns the number of bars dropped."""
    o, h, lo, c = (np.array(a, dtype=np.float32) for a in (open_, high, low, close))
    v = np.array(volume, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        bad = ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & np.isfinite(c))
        bad |= (o <= 0) | (h <= 0) | (lo <= 0) | (c <= 0) | (h < lo)
    dropped = int((bad & np.isfinite(c)).sum())
    for a in (o, h, lo, c):
        a[bad] = np.nan
    v[bad | ~np.isfinite(v) | (v < 0)] = 0.0
    return o, h, lo, c, v, dropped


def session_starts(session_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(start column of each session, local session ordinal of every minute)."""
    sidx = np.asarray(session_index)
    starts = np.flatnonzero(np.r_[True, np.diff(sidx) != 0])
    local = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(sidx)]))
    return starts, local


def session_daily(close: np.ndarray, volume: np.ndarray, session_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(last finite close, dollar volume) per symbol and session; NaN close / 0 volume if no bars that session."""
    starts, _ = session_starts(session_index)
    ends = np.r_[starts[1:], close.shape[1]]
    n_sym, n_sess = close.shape[0], len(starts)
    last = np.full((n_sym, n_sess), np.nan, np.float64)
    dollars = np.zeros((n_sym, n_sess), np.float64)
    for j, (s, e) in enumerate(zip(starts, ends, strict=True)):
        c = np.asarray(close[:, s:e], dtype=np.float64)
        ok = np.isfinite(c)
        any_ok = ok.any(axis=1)
        k = (e - s - 1) - np.argmax(ok[:, ::-1], axis=1)
        last[any_ok, j] = c[any_ok, k[any_ok]]
        dollars[:, j] = np.nansum(c * np.asarray(volume[:, s:e], dtype=np.float64), axis=1)
    return last, dollars


def _prior_median(x: np.ndarray, lookback: int, min_obs: int) -> np.ndarray:
    """Median of the ``lookback`` sessions strictly before each session; NaN until ``min_obs`` finite values."""
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        lo = max(0, j - lookback)
        w = x[:, lo:j]
        if w.shape[1] == 0:
            continue
        enough = np.isfinite(w).sum(axis=1) >= min_obs
        if enough.any():
            out[enough, j] = np.nanmedian(w[enough], axis=1)
    return out


def liquidity_eligibility(
    last_close: np.ndarray,
    dollar_volume: np.ndarray,
    *,
    lookback: int = 60,
    min_obs: int = 45,
    min_price: float = 5.0,
    min_dollar_volume: float = 10_000_000.0,
) -> np.ndarray:
    """Bool (symbol, session): prior-``lookback`` median close and dollar volume clear the thresholds.

    Sessions with fewer than ``min_obs`` prior observations are ineligible, so history is never imputed.
    """
    dv = np.where(last_close > 0, dollar_volume, np.nan)
    px = _prior_median(last_close, lookback, min_obs)
    vol = _prior_median(dv, lookback, min_obs)
    with np.errstate(invalid="ignore"):
        return (px >= min_price) & (vol >= min_dollar_volume)


def split_exclusion(last_close: np.ndarray, *, exclude_sessions: int = 20, tolerance: float = 0.06) -> np.ndarray:
    """Bool (symbol, session): True where the session is on or within ``exclude_sessions`` after a split-like jump.

    A jump is ``close[d] / close[d-1]`` within ``tolerance`` (relative) of a ratio or its inverse.
    Ordinary large moves of the same size are excluded too; this is a conservative screen, not an adjustment.
    """
    n_sym, n_sess = last_close.shape
    flagged = np.zeros((n_sym, n_sess), bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = last_close[:, 1:] / last_close[:, :-1]
    hit = np.zeros_like(r, dtype=bool)
    for ratio in SPLIT_RATIOS:
        hit |= np.abs(r / ratio - 1) <= tolerance
        hit |= np.abs(r * ratio - 1) <= tolerance
    jump = np.zeros((n_sym, n_sess), bool)
    jump[:, 1:] = hit
    for d in range(n_sess):
        if jump[:, d].any():
            flagged[jump[:, d], d : d + exclude_sessions + 1] = True
    return flagged
