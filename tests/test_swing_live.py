import numpy as np
import pandas as pd

from gexlab.swing_live import closed_sessions, evaluate, rank_candidates


def test_rank_prefers_low_gex_and_strong_trend():
    c = pd.DataFrame({"symbol": ["A", "B", "C"], "gex_pct": [0.1, 0.9, np.nan],
                      "trend_pct": [20.0, 5.0, 30.0], "rsi2": [5, 5, 5]})
    r = rank_candidates(c)
    assert list(r["symbol"])[0] == "A" and r["score"].iloc[0] < r["score"].iloc[-1]


def test_closed_sessions_drops_unfinished_bar():
    idx = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"])
    d = pd.DataFrame({"close": [1, 2, 3]}, index=idx)
    now = pd.Timestamp("2026-12-07 07:00", tz="America/New_York")
    assert closed_sessions(d, now).index[-1] == pd.Timestamp("2026-12-04")
    late = pd.Timestamp("2026-12-07 17:00", tz="America/New_York")
    assert closed_sessions(d, late).index[-1] == pd.Timestamp("2026-12-07")


def test_evaluate_buy_and_earnings_skip():
    c = np.r_[np.linspace(100, 130, 210), [127, 124, 121]]
    idx = pd.bdate_range("2025-01-01", periods=len(c))
    d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    assert evaluate("X", d)["action"] == "BUY at open"
    et = pd.DataFrame({"symbol": ["X"], "date": [idx[-1] + pd.offsets.BDay(3)], "time": ["time-pre-market"]})
    assert evaluate("X", d, earn_table=et)["action"].startswith("skip")
    held = evaluate("X", d, held_since=idx[-3], earn_table=et.assign(date=idx[-1] + pd.offsets.BDay(1)))
    assert held["action"].startswith("SELL at open (earnings")


def test_read_evening_keeps_empty_action(tmp_path):
    from gexlab import daily
    f = tmp_path / "evening.csv"
    pd.DataFrame({"symbol": ["A", "B"], "action": ["", "BUY at open"], "next_earn_gap": ["", ""],
                  "rsi2": [50.0, 5.0]}).to_csv(f, index=False)
    ev = daily.read_evening(f)
    assert list(ev["action"]) == ["", "BUY at open"]
    assert len(ev[ev["action"].str.startswith(("BUY", "skip"))]) == 1


def test_market_filter_blocks_entries_not_exits():
    c = np.r_[np.linspace(100, 130, 210), [127, 124, 121]]
    idx = pd.bdate_range("2025-01-01", periods=len(c))
    d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    assert evaluate("X", d, market_up=False)["action"].startswith("skip (market")
    assert evaluate("X", d, held_since=idx[-3], market_up=False)["action"] == "hold"
