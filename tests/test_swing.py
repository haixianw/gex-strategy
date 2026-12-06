import numpy as np
import pandas as pd

from gexlab.costs import IBKRProCosts
from gexlab.swing import portfolio, symbol_trades


def _daily(close):
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": 1}, index=idx)


def test_pullback_trade_entry_next_open_exit_after_sma5():
    up = list(np.linspace(100, 130, 210))
    path = up + [127, 124, 121, 125, 129, 133, 134, 135]
    t = symbol_trades(_daily(path), entry_rsi=10, exit="sma5", trend=200)
    assert len(t) == 1
    r = t.iloc[0]
    d = _daily(path)
    assert r["entry_date"] == d.index[d.index.get_loc(r["signal_date"]) + 1]
    assert r["entry"] == d.loc[r["entry_date"], "open"] and r["ret"] > 0


def test_portfolio_respects_settlement_and_slots():
    nocost = IBKRProCosts(exchange_fee=0, clearing_fee=0, sell_reg_bps=0, slippage_bps=0)
    d = pd.bdate_range("2024-03-04", periods=6)
    tr = pd.DataFrame([
        {"symbol": "A", "entry_date": d[0], "exit_date": d[2], "entry": 100.0, "exit": 110.0, "rsi2": 5, "hold_days": 2},
        {"symbol": "B", "entry_date": d[2], "exit_date": d[4], "entry": 50.0, "exit": 50.0, "rsi2": 5, "hold_days": 2},
        {"symbol": "C", "entry_date": d[3], "exit_date": d[5], "entry": 10.0, "exit": 10.0, "rsi2": 5, "hold_days": 2},
    ])
    tk, eq = portfolio(tr, 1000.0, max_pos=1, costs=nocost)
    # A's sale on d[2] settles d[3]: B (same day) has no cash, C on d[3] can be taken
    assert list(tk["symbol"]) == ["A", "C"]


def test_earnings_rule_blocks_entry_and_exits_before_report():
    from gexlab.earnings import gap_days

    up = list(np.linspace(100, 130, 210))
    path = up + [127, 124, 121, 120, 119, 118, 117, 125, 129, 133]
    d = _daily(path)
    base = symbol_trades(d, entry_rsi=10, exit="sma5", trend=200)
    assert len(base) == 1
    e = base.iloc[0]["entry_date"]
    # report gap 2 sessions after entry -> no entry
    blocked = symbol_trades(d, entry_rsi=10, exit="sma5", trend=200,
                            gap_days={d.index[d.index.get_loc(e) + 2]})
    assert blocked.empty or (blocked["entry_date"] > d.index[d.index.get_loc(e) + 2]).all()
    # report gap 6 sessions after entry (outside the 5-session block) -> enter, sell at the close before
    g = d.index[d.index.get_loc(e) + 5]
    t = symbol_trades(d, entry_rsi=10, exit="sma5", trend=200, gap_days={g})
    assert t.iloc[0]["entry_date"] == e and t.iloc[0]["reason"] == "earnings"
    k = d.index.get_loc(g) - 1
    assert t.iloc[0]["exit"] == d["close"].iloc[k] and t.iloc[0]["exit_date"] == g
    # mapping of report time to the gap session
    tbl = pd.DataFrame({"symbol": ["X", "X", "X"], "date": pd.to_datetime(["2024-03-05", "2024-04-05", "2024-05-07"]),
                        "time": ["time-pre-market", "time-after-hours", "time-not-supplied"]})
    gd = gap_days(tbl, "X")
    assert pd.Timestamp("2024-03-05") in gd and pd.Timestamp("2024-04-08") in gd
    assert {pd.Timestamp("2024-05-07"), pd.Timestamp("2024-05-08")} <= gd
