"""Live helpers for the daily swing rule (shared by swing_signals.py and swing_pick.py).

evaluate()  : one symbol's state after a CLOSED session -> BUY candidate / hold / SELL / nothing,
              with the earnings rule (no entry within 5 sessions of a report gap; sell before it).
rank_candidates(): the cross-sectional choice validated in swing_study section 4 / swing_rank_check:
              score = mean of (GEX percentile rank, ascending) and (trend = close/SMA200-1 rank,
              descending) among TODAY's candidates; missing GEX ranks last. Lowest score bought first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import earnings
from .swing import add_indicators

NY = "America/New_York"


def closed_sessions(d: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop the bar of a session that has not closed yet (today before 16:15 ET, or a 'next day'
    bar that starts with the 21:00 overnight session under 23-hour trading)."""
    now = now or pd.Timestamp.now(tz=NY)
    today = pd.Timestamp(now.date())
    after_close = now.hour * 60 + now.minute >= 16 * 60 + 15
    return d[(d.index < today) | ((d.index == today) & after_close)]


def evaluate(symbol: str, d: pd.DataFrame, held_since: pd.Timestamp | None = None,
             earn_table: pd.DataFrame | None = None, entry_rsi: float = 10, max_hold: int = 10,
             earn_skip: int = 5, market_up: bool = True) -> dict:
    """d = daily OHLC of CLOSED sessions. Returns a row dict with 'action'.
    market_up=False (SPY closed below its SMA200): no new entries, exits unchanged."""
    d = add_indicators(d, 200)
    r = d.iloc[-1]
    last = d.index[-1]
    row = {"symbol": symbol, "date": last.strftime("%Y-%m-%d"), "close": round(r["close"], 2),
           "sma200": round(r["sma_trend"], 2), "sma5": round(r["sma5"], 2), "rsi2": round(r["rsi2"], 1),
           "trend_pct": round((r["close"] / r["sma_trend"] - 1) * 100, 1) if np.isfinite(r["sma_trend"]) else np.nan,
           "next_earn_gap": "", "action": ""}
    et = earn_table if earn_table is not None else pd.DataFrame()
    nxt = sorted(g for g in earnings.gap_days(et, symbol) if g > last) if not et.empty else []
    to_gap = int(np.busday_count(last.date(), nxt[0].date())) if nxt else 99
    if nxt:
        row["next_earn_gap"] = nxt[0].strftime("%Y-%m-%d")
    if held_since is not None:
        days = int(np.busday_count(held_since.date(), last.date())) + 1
        row["held_days"] = days
        if to_gap <= 1:
            row["action"] = "SELL at open (earnings gap tomorrow: rule wanted today's close)"
        elif r["close"] > r["sma5"]:
            row["action"] = "SELL at open (close > SMA5)"
        elif to_gap == 2:
            row["action"] = "SELL tomorrow before the close (earnings)"
        elif days >= max_hold:
            row["action"] = f"SELL at open ({max_hold} days)"
        else:
            row["action"] = "hold"
    elif np.isfinite(r["sma_trend"]) and r["close"] > r["sma_trend"] and r["rsi2"] < entry_rsi:
        if not market_up:
            row["action"] = "skip (market: SPY below SMA200)"
        else:
            row["action"] = "BUY at open" if to_gap > earn_skip else f"skip (earnings within {earn_skip} sessions)"
    return row


def rank_candidates(c: pd.DataFrame, gex_col: str = "gex_pct", trend_col: str = "trend_pct",
                    w_gex: float = 0.5) -> pd.DataFrame:
    """Add 'score' (0 = best) and sort. c holds today's BUY candidates."""
    c = c.copy()
    r_gex = c[gex_col].rank(pct=True).fillna(1.0)
    r_trend = c[trend_col].rank(pct=True, ascending=False).fillna(1.0)
    c["score"] = (w_gex * r_gex + (1 - w_gex) * r_trend).round(3)
    return c.sort_values(["score", "rsi2"])
