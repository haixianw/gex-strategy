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


def find_fvgs(bars: pd.DataFrame, three_same_color: bool = True, min_gap_bps: float = 2.0,
              shorts: bool = True) -> pd.DataFrame:
    o, h, l, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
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
            if (l[i] - h[i - 2]) / px * 1e4 >= min_gap_bps:
                rows.append((bars.index[i], 1, h[i - 2], l[i], l[i - 2]))
        elif shorts and h[i] < l[i - 2] and (not three_same_color or (dn[i - 2] and dn[i - 1] and dn[i])):
            if (l[i - 2] - h[i]) / px * 1e4 >= min_gap_bps:
                rows.append((bars.index[i], -1, h[i], l[i - 2], h[i - 2]))
    # columns: bottom/top of the gap, and the far extreme of candle 1 (for "first_low" stops)
    return pd.DataFrame(rows, columns=["time", "dir", "bottom", "top", "candle1_extreme"]).set_index("time")


def fvg_signals(bars: pd.DataFrame, entry: str = "top", stop: str = "first_low", expire: int = 12,
                three_same_color: bool = True, min_gap_bps: float = 2.0, shorts: bool = True) -> pd.DataFrame:
    """Convert gaps into limit-order signals for gexlab.backtest.run(signals=...)."""
    g = find_fvgs(bars, three_same_color, min_gap_bps, shorts)
    rows = []
    for t, r in g.iterrows():
        if r["dir"] == 1:
            lim = r["top"] if entry == "top" else (r["top"] + r["bottom"]) / 2
            stp = r["candle1_extreme"] if stop == "first_low" else r["bottom"]
            rows.append((t, 1, lim, stp, "FVG_UP", expire, r["bottom"]))
        else:
            lim = r["bottom"] if entry == "top" else (r["top"] + r["bottom"]) / 2
            stp = r["candle1_extreme"] if stop == "first_low" else r["top"]
            rows.append((t, -1, lim, stp, "FVG_DN", expire, r["top"]))
    cols = ["time", "dir", "limit", "stop", "signal", "expire_bars", "invalid"]
    return pd.DataFrame(rows, columns=cols).set_index("time")
