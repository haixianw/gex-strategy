"""Fair Value Gap (FVG) detection and retracement-entry signals.

User's rule (2026-12-03): three consecutive UP candles; if the 1st candle's HIGH is
below the 3rd candle's LOW, the space between them is a bullish gap. When price later
pulls back INTO that gap, buy. (Mirror rule for shorts: three DOWN candles, 1st LOW
above 3rd HIGH.)

The gap is known at the close of candle 3, so orders are only active from the next bar.
Choices that are parameters (defaults in brackets):
  entry   : where the limit buy sits inside the gap: "top" (first touch) | "mid" ["top"]
  stop    : "first_low" (low of candle 1) | "gap_bottom" (high of candle 1) ["first_low"]
  expire  : order lifetime in bars [12 = 1 hour]
  invalid : cancel if a bar CLOSES below the gap bottom before filling
  three_same_color : require all three candles to be up (down) candles [True]
  min_gap_bps : ignore tiny gaps smaller than this, in bps of price [2]
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average true range of the bars (uses only past and current bar)."""
    prev_c = bars["close"].shift()
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev_c).abs(),
                    (bars["low"] - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def find_fvgs(bars: pd.DataFrame, three_same_color: bool = True, min_gap_bps: float = 2.0,
              shorts: bool = True, min_gap_atr: float = 0.0) -> pd.DataFrame:
    o, h, l, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(bars).to_numpy()
    up = c > o
    dn = c < o
    rows = []
    same_day = pd.Series(bars.index.date, index=bars.index)
    sd = same_day.to_numpy()
    for i in range(2, len(bars)):
        if not (sd[i] == sd[i - 2]):
            continue  # don't build gaps across the overnight
        px = c[i]
        if l[i] > h[i - 2] and (not three_same_color or (up[i - 2] and up[i - 1] and up[i])):
            gap = l[i] - h[i - 2]
            if gap / px * 1e4 >= min_gap_bps and gap >= min_gap_atr * a[i]:
                rows.append((bars.index[i], 1, h[i - 2], l[i], l[i - 2], a[i]))
        elif shorts and h[i] < l[i - 2] and (not three_same_color or (dn[i - 2] and dn[i - 1] and dn[i])):
            gap = l[i - 2] - h[i]
            if gap / px * 1e4 >= min_gap_bps and gap >= min_gap_atr * a[i]:
                rows.append((bars.index[i], -1, h[i], l[i - 2], h[i - 2], a[i]))
    # columns: bottom/top of the gap, and the far extreme of candle 1 (for "first_low" stops)
    return pd.DataFrame(rows, columns=["time", "dir", "bottom", "top", "candle1_extreme", "atr"]).set_index("time")


def fvg_signals(bars: pd.DataFrame, entry: str = "top", stop: str = "first_low", expire: int = 12,
                three_same_color: bool = True, min_gap_bps: float = 2.0, shorts: bool = True,
                min_gap_atr: float = 0.0, stop_buffer_atr: float = 0.0) -> pd.DataFrame:
    """Convert gaps into limit-order signals for gexlab.backtest.run(signals=...)."""
    g = find_fvgs(bars, three_same_color, min_gap_bps, shorts, min_gap_atr)
    rows = []
    for t, r in g.iterrows():
        if r["dir"] == 1:
            lim = r["top"] if entry == "top" else (r["top"] + r["bottom"]) / 2
            stp = (r["candle1_extreme"] if stop == "first_low" else r["bottom"]) - stop_buffer_atr * r["atr"]
            rows.append((t, 1, lim, stp, "FVG_UP", expire, r["bottom"], (r["top"] - r["bottom"]) / r["atr"]))
        else:
            lim = r["bottom"] if entry == "top" else (r["top"] + r["bottom"]) / 2
            stp = (r["candle1_extreme"] if stop == "first_low" else r["top"]) + stop_buffer_atr * r["atr"]
            rows.append((t, -1, lim, stp, "FVG_DN", expire, r["top"], (r["top"] - r["bottom"]) / r["atr"]))
    # score = gap size in units of ATR, comparable across symbols
    cols = ["time", "dir", "limit", "stop", "signal", "expire_bars", "invalid", "score"]
    return pd.DataFrame(rows, columns=cols).set_index("time")


def after_bos_filter(bars: pd.DataFrame, within: int | None = 6, include_choch: bool = True) -> pd.DataFrame:
    """Allow-mask: trade FVGs only in the direction of the current structure trend,
    and (if `within` is set) only if the latest break in that direction happened within
    `within` bars. `bars` must be the output of structure.detect_structure.
    """
    ups = ("BOS_UP", "CHOCH_UP") if include_choch else ("BOS_UP",)
    dns = ("BOS_DN", "CHOCH_DN") if include_choch else ("BOS_DN",)
    n = len(bars)
    ev = bars["event"].to_numpy()
    trend = bars["trend"].to_numpy()
    day = bars.index.date
    since_up = np.full(n, 10**9)
    since_dn = np.full(n, 10**9)
    lu = ld = None
    for i in range(n):
        if i and day[i] != day[i - 1]:
            lu = ld = None
        if ev[i] in ups:
            lu = i
        if ev[i] in dns:
            ld = i
        if lu is not None:
            since_up[i] = i - lu
        if ld is not None:
            since_dn[i] = i - ld
    lim = within if within is not None else 10**8
    return pd.DataFrame({"long": (trend == 1) & (since_up <= lim),
                         "short": (trend == -1) & (since_dn <= lim)}, index=bars.index)
