import numpy as np
import pandas as pd

from gexlab.backtest import BacktestConfig, run
from gexlab.costs import IBKRProCosts
from gexlab.fvg import find_fvgs, fvg_signals

NOCOST = IBKRProCosts(plan="fixed", sell_reg_bps=0, slippage_bps=0)


def bars(ohlc, start="2026-12-01 09:30"):
    idx = pd.date_range(start, periods=len(ohlc), freq="5min", tz="America/New_York")
    return pd.DataFrame(ohlc, columns=["open", "high", "low", "close"], index=idx)


# three up candles with gap between candle1 high (100.5) and candle3 low (101.0)
BASE = [
    (99.8, 100.5, 99.5, 100.4),   # 1
    (100.4, 101.6, 100.3, 101.5),  # 2
    (101.5, 102.2, 101.0, 102.1),  # 3  -> gap [100.5, 101.0]
]


def test_bullish_gap_detected():
    g = find_fvgs(bars(BASE))
    assert len(g) == 1
    r = g.iloc[0]
    assert r.dir == 1 and r.bottom == 100.5 and r.top == 101.0 and r.candle1_extreme == 99.5


def test_no_gap_if_not_three_up():
    b = BASE.copy()
    b[1] = (101.5, 101.6, 100.3, 100.4)  # middle candle is down
    assert find_fvgs(bars(b)).empty
    assert len(find_fvgs(bars(b), three_same_color=False)) == 1


def test_retracement_fill_and_target():
    seq = BASE + [
        (102.1, 102.3, 101.6, 101.7),  # no touch yet
        (101.7, 101.8, 100.9, 101.2),  # touches 101.0 -> filled at 101.0, stop 99.5 (risk 1.5)
        (101.2, 103.0, 101.1, 102.9),
        (102.9, 104.2, 102.8, 104.1),  # 2R target 104.0 hit
    ]
    b = bars(seq)
    tr, _ = run(b, BacktestConfig(equity=25_000, costs=NOCOST), signals=fvg_signals(b))
    t = tr.iloc[0]
    assert t.entry == 101.0 and t.stop == 99.5
    assert t.reason == "target" and t.exit == 104.0


def test_order_expires():
    # price does not come back into the gap within 2 bars -> order expires, no trade
    seq = BASE + [(102.1, 102.5, 101.5, 102.4)] * 3 + [(102.4, 102.4, 100.8, 101.0)]
    b = bars(seq)
    sig = fvg_signals(b, expire=2)
    tr, _ = run(b, BacktestConfig(equity=25_000, costs=NOCOST), signals=sig)
    assert tr.empty


def test_after_bos_filter_window():
    from gexlab.fvg import after_bos_filter
    idx = pd.date_range("2026-12-01 09:30", periods=10, freq="5min", tz="America/New_York")
    b = pd.DataFrame({"event": [""] * 10, "trend": [0] + [1] * 9}, index=idx)
    b.iloc[1, 0] = "BOS_UP"
    m = after_bos_filter(b, within=3)
    assert list(m["long"]) == [False, True, True, True, True, False, False, False, False, False]
    assert not m["short"].any()
