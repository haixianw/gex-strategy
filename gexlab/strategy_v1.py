"""FVG-after-BOS strategy, rule set v1 (2026-12-03).

Chosen from a robustness grid (scripts/fvg_grid.py) by worst case across SPY/QQQ and
two time halves on only ~60 sessions of data: treat as a PRELIMINARY rule set to be
re-tested on multi-year data and with the GEX regime filter.

1. Context : a BOS (or CHOCH) in the trade direction within the last 6 bars (30 min),
             and the structure trend points the same way.
2. Setup   : three same-colour 5m candles; gap between candle 1 and candle 3 >= 2 bps.
3. Entry   : limit order at the MIDDLE of the gap, valid 12 bars (1 hour);
             cancelled if a bar closes beyond the far side of the gap.
4. Stop    : candle 1's low (high for shorts) minus 0.1 x ATR(14).
5. Exit    : 3R target, otherwise flat at 15:55. No breakeven stop.
6. Risk    : 0.5% of equity per trade, max 2x leverage, max 3 trades/day,
             stop for the day after -1.5%. Signals only 09:45-15:30.
"""
from __future__ import annotations

import pandas as pd

from .backtest import BacktestConfig, run
from .fvg import after_bos_filter, fvg_signals
from .structure import detect_structure


def config(**overrides) -> BacktestConfig:
    kw = dict(target_r=3.0, breakeven_at_r=None, first_entry_time="09:45",
              last_entry_time="15:30", max_trades_per_day=3, risk_per_trade=0.005)
    kw.update(overrides)
    return BacktestConfig(**kw)


def signals(bars_with_structure: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig = fvg_signals(bars_with_structure, entry="mid", stop="first_low", expire=12,
                      min_gap_bps=2.0, stop_buffer_atr=0.1)
    allow = after_bos_filter(bars_with_structure, within=6)
    return sig, allow


def backtest(bars: pd.DataFrame, regime_allow: pd.DataFrame | None = None, **cfg_overrides):
    """bars: raw OHLC. regime_allow: optional extra filter (e.g. GEX) AND-ed with the BOS context."""
    b = detect_structure(bars, 3, 3)
    sig, allow = signals(b)
    if regime_allow is not None:
        ra = regime_allow.reindex(b.index).fillna(False)
        allow = allow & ra[["long", "short"]]
    return run(b, config(**cfg_overrides), allow=allow, signals=sig)
