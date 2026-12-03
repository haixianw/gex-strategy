"""Price-structure detection on OHLC bars: swing points, BOS and CHOCH.

Definitions (configurable, chosen to be free of look-ahead):
- Swing high at bar i: high[i] is strictly greater than the previous `left`
  highs and >= the next `right` highs. It only becomes KNOWN at bar i+right
  (the `confirmed_at` column), so signals never use future data.
- BOS (break of structure): price breaks the most recent unbroken confirmed
  swing in the direction of the current trend (or when no trend yet).
- CHOCH (change of character): price breaks the most recent unbroken swing
  AGAINST the current trend, flipping the trend.
- break_on="close": a close beyond the swing level counts; "wick" uses high/low.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_swings(bars: pd.DataFrame, left: int = 3, right: int = 3) -> pd.DataFrame:
    """Return swing points: columns [bar, confirmed_at, kind ('H'/'L'), price]."""
    h = bars["high"].to_numpy()
    lo = bars["low"].to_numpy()
    n = len(bars)
    rows = []
    for i in range(left, n - right):
        if h[i] > h[i - left:i].max() and h[i] >= h[i + 1:i + right + 1].max():
            rows.append((i, i + right, "H", h[i]))
        if lo[i] < lo[i - left:i].min() and lo[i] <= lo[i + 1:i + right + 1].min():
            rows.append((i, i + right, "L", lo[i]))
    return pd.DataFrame(rows, columns=["bar", "confirmed_at", "kind", "price"])


def detect_structure(bars: pd.DataFrame, left: int = 3, right: int = 3,
                     break_on: str = "close", reset_daily: bool = True) -> pd.DataFrame:
    """Annotate bars with structure events.

    Adds columns:
      event  : '' | 'BOS_UP' | 'BOS_DN' | 'CHOCH_UP' | 'CHOCH_DN'
      level  : swing price that was broken
      trend  : +1 / -1 / 0 after this bar
      last_swing_high / last_swing_low : latest confirmed unbroken swings (known at this bar)
    If reset_daily and the index is a DatetimeIndex, structure restarts each session.
    """
    if reset_daily and isinstance(bars.index, pd.DatetimeIndex):
        parts = [detect_structure(g, left, right, break_on, reset_daily=False)
                 for _, g in bars.groupby(bars.index.date)]
        return pd.concat(parts) if parts else bars.assign(event="", level=np.nan, trend=0)

    swings = find_swings(bars, left, right)
    by_conf: dict[int, list] = {}
    for s in swings.itertuples():
        by_conf.setdefault(s.confirmed_at, []).append(s)

    hi_src = bars["close"] if break_on == "close" else bars["high"]
    lo_src = bars["close"] if break_on == "close" else bars["low"]
    hi_arr, lo_arr = hi_src.to_numpy(), lo_src.to_numpy()

    n = len(bars)
    events = [""] * n
    levels = np.full(n, np.nan)
    trends = np.zeros(n, dtype=int)
    ls_hi = np.full(n, np.nan)
    ls_lo = np.full(n, np.nan)

    swing_high = swing_low = None  # latest confirmed, unbroken
    trend = 0
    for i in range(n):
        for s in by_conf.get(i, []):
            if s.kind == "H":
                swing_high = s.price
            else:
                swing_low = s.price
        if swing_high is not None and hi_arr[i] > swing_high:
            events[i] = "CHOCH_UP" if trend == -1 else "BOS_UP"
            levels[i] = swing_high
            trend = 1
            swing_high = None
        elif swing_low is not None and lo_arr[i] < swing_low:
            events[i] = "CHOCH_DN" if trend == 1 else "BOS_DN"
            levels[i] = swing_low
            trend = -1
            swing_low = None
        trends[i] = trend
        ls_hi[i] = np.nan if swing_high is None else swing_high
        ls_lo[i] = np.nan if swing_low is None else swing_low

    out = bars.copy()
    out["event"] = events
    out["level"] = levels
    out["trend"] = trends
    out["last_swing_high"] = ls_hi
    out["last_swing_low"] = ls_lo
    return out
