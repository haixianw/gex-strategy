import numpy as np
import pandas as pd

from gexlab.backtest import BacktestConfig, run, stats
from gexlab.costs import IBKRProCosts

NOCOST = IBKRProCosts(plan="fixed", sell_reg_bps=0, slippage_bps=0)


def make_bars(events, closes, start="2026-12-01 09:30"):
    idx = pd.date_range(start, periods=len(closes), freq="5min", tz="America/New_York")
    c = np.asarray(closes, float)
    df = pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2, "close": c}, index=idx)
    df["event"] = events
    df["last_swing_high"] = np.nan
    df["last_swing_low"] = c - 1.0
    df["trend"] = 0
    return df


def test_long_hits_target_next_bar_entry():
    closes = [100, 100, 100.5, 101, 101.5, 102, 102.5, 103, 103.4]
    ev = ["", "BOS_UP"] + [""] * 7
    cfg = BacktestConfig(equity=25_000, costs=NOCOST, target_r=2.0)
    tr, eq = run(make_bars(ev, closes), cfg)
    assert len(tr) == 1
    t = tr.iloc[0]
    # signal on bar 1 -> entry at bar 2 open (100.5); stop = swing low at bar 1 (99.0)
    assert t.entry == 100.5 and t.stop == 99.0
    assert t.reason == "target" and abs(t.exit - (100.5 + 2 * 1.5)) < 1e-9
    assert abs(t.r_multiple - 2.0) < 0.05  # small $1 min commission each side


def test_stop_wins_when_both_hit_and_eod_flat():
    closes = [100, 100, 100.5, 100.5]
    ev = ["", "BOS_UP", "", ""]
    b = make_bars(ev, closes)
    b.iloc[3, b.columns.get_loc("low")] = 95      # huge range bar hits stop
    b.iloc[3, b.columns.get_loc("high")] = 110    # ...and target
    tr, _ = run(b, BacktestConfig(costs=NOCOST))
    assert tr.iloc[0].reason == "stop"


def test_regime_filter_blocks_entries():
    closes = [100, 100, 100.5, 101, 102, 103]
    ev = ["", "BOS_UP", "", "", "", ""]
    b = make_bars(ev, closes)
    allow = pd.DataFrame({"long": False, "short": False}, index=b.index)
    tr, _ = run(b, BacktestConfig(costs=NOCOST), allow=allow)
    assert tr.empty


def test_eod_exit_and_sizing():
    closes = [100] * 76 + [100.2, 100.3]  # 78 bars: 09:30 .. 15:55
    ev = [""] * 78
    ev[70] = "BOS_UP"  # 15:20 signal
    tr, eq = run(make_bars(ev, closes), BacktestConfig(equity=25_000, costs=NOCOST, target_r=None))
    t = tr.iloc[0]
    assert t.reason == "eod"
    # risk 0.5% of 25k = 125$, risk/share 1.0 -> 125 shares
    assert t.shares == 125
    s = stats(tr, eq, 25_000)
    assert s["trades"] == 1


def test_cash_account_limits_daily_buying():
    # two signals in one day; with a cash account and 1x, the 2nd trade can only use leftover settled cash
    closes = [100.0] * 20
    ev = [""] * 20
    ev[1] = "BOS_UP"
    ev[5] = "BOS_UP"
    b = make_bars(ev, closes)
    b.iloc[3, b.columns.get_loc("low")] = 98.0  # stop out trade 1 (stop 99)
    cfg = BacktestConfig(equity=1000, risk_per_trade=0.5, costs=NOCOST, cash_account=True, target_r=None)
    tr, _ = run(b, cfg)
    assert tr.iloc[0].shares == 10          # 1000$ / 100 -> 10 shares (cash cap)
    assert len(tr) == 1                     # no settled cash left for the second buy


def test_flat_on_early_close_day():
    import numpy as np
    import pandas as pd
    from gexlab.backtest import BacktestConfig, run, _signal_frame
    idx = pd.date_range("2026-11-27 09:30", "2026-11-27 12:55", freq="5min", tz="America/New_York").append(
        pd.date_range("2026-11-30 09:30", "2026-11-30 10:00", freq="5min", tz="America/New_York"))
    px = np.full(len(idx), 100.0)
    bars = pd.DataFrame({"open": px, "high": px + 0.05, "low": px - 0.05, "close": px}, index=idx)
    sig = _signal_frame([(idx[10], 1, np.nan, 99.0, "test", 1, np.nan)])
    tr, _ = run(bars, BacktestConfig(target_r=None), signals=sig)
    assert len(tr) == 1 and tr.iloc[0]["reason"] == "eod"
    assert tr.iloc[0]["exit_time"].date() == idx[10].date()


def test_no_stop_holds_until_close():
    import numpy as np
    import pandas as pd
    from gexlab.backtest import BacktestConfig, run, _signal_frame
    idx = pd.date_range("2026-12-01 09:30", "2026-12-01 15:55", freq="5min", tz="America/New_York")
    px = np.linspace(100, 97, len(idx))
    bars = pd.DataFrame({"open": px, "high": px + 0.02, "low": px - 0.02, "close": px}, index=idx)
    sig = _signal_frame([(idx[5], 1, np.nan, 99.5, "t", 1, np.nan)])
    tr, _ = run(bars, BacktestConfig(use_stop=False, target_r=3.0, equity=10_000, max_leverage=1.0), signals=sig)
    assert len(tr) == 1 and tr.iloc[0]["reason"] == "eod"
    assert tr.iloc[0]["shares"] == int(10_000 / tr.iloc[0]["entry"])
