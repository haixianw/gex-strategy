"""GEX regime: compare each symbol's Net GEX with its OWN history (no look-ahead)."""
from __future__ import annotations

import pandas as pd


def trailing_percentile(x: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Percentile (0..1) of today's value within the previous `window` days INCLUDING today.
    Uses only data up to and including the current day."""
    return x.rolling(window, min_periods=min_periods).apply(lambda w: (w <= w[-1]).mean(), raw=True)


def daily_regime(gex_daily: pd.DataFrame, max_pct: float = 0.2, require_negative: bool = True,
                 window: int = 252) -> pd.Series:
    """True on days whose open Net GEX is in the lowest `max_pct` of its own trailing history
    (and below zero if require_negative)."""
    pct = trailing_percentile(gex_daily["net_gex"], window)
    ok = pct <= max_pct
    if require_negative:
        ok &= gex_daily["net_gex"] < 0
    return ok.fillna(False)


def to_bar_allow(bars_index: pd.DatetimeIndex, day_ok: pd.Series, long: bool = True,
                 short: bool = True) -> pd.DataFrame:
    """Broadcast a daily True/False regime onto intraday bars as an allow-mask."""
    m = pd.Series(day_ok.values, index=pd.to_datetime(day_ok.index).date)
    v = pd.Series(bars_index.date, index=bars_index).map(m).fillna(False).astype(bool)
    return pd.DataFrame({"long": v & long, "short": v & short}, index=bars_index)
