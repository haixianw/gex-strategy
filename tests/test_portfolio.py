import numpy as np
import pandas as pd

from gexlab.backtest import BacktestConfig
from gexlab.costs import IBKRProCosts
from gexlab.portfolio import run_portfolio

NOCOST = IBKRProCosts(plan="fixed", sell_reg_bps=0, slippage_bps=0)


def flat_bars(px, n=20):
    idx = pd.date_range("2026-12-01 09:30", periods=n, freq="5min", tz="America/New_York")
    c = np.full(n, float(px))
    return pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c}, index=idx)


def sig(t, limit, stop, score):
    return pd.DataFrame([{"dir": 1, "limit": limit, "stop": stop, "signal": "FVG_UP",
                          "expire_bars": 5, "invalid": np.nan, "score": score}], index=[t])


def test_picks_highest_score_and_one_position():
    a, b = flat_bars(100), flat_bars(50)
    t = a.index[3]
    sigs = {"A": sig(t, 100.0, 99.0, 0.5), "B": sig(t, 50.0, 49.5, 1.2)}
    tr, _ = run_portfolio({"A": a, "B": b}, sigs, cfg=BacktestConfig(equity=10_000, costs=NOCOST))
    assert len(tr) == 1 and tr.iloc[0].symbol == "B"


def test_position_fraction_caps_notional():
    a = flat_bars(100)
    t = a.index[3]
    cfg = BacktestConfig(equity=10_000, costs=NOCOST, risk_per_trade=0.5, max_position_frac=0.25,
                         max_leverage=1.0)
    tr, _ = run_portfolio({"A": a}, {"A": sig(t, 100.0, 99.0, 1.0)}, cfg=cfg)
    assert tr.iloc[0].shares == 25
