import numpy as np
import pandas as pd

from gexlab.regime import daily_regime, to_bar_allow, trailing_percentile


def test_trailing_percentile_no_lookahead():
    x = pd.Series(np.arange(100.0))
    p = trailing_percentile(x, window=50, min_periods=10)
    assert np.isnan(p.iloc[5]) and p.iloc[60] == 1.0
    y = x.copy()
    y.iloc[80:] = -1000  # future change must not affect earlier values
    assert trailing_percentile(y, 50, 10).iloc[:80].equals(p.iloc[:80])


def test_daily_regime_and_broadcast():
    days = pd.bdate_range("2026-01-01", periods=80)
    g = pd.DataFrame({"net_gex": np.r_[np.linspace(1, 2, 79), -5.0]}, index=days)
    ok = daily_regime(g, max_pct=0.2, window=60)
    assert ok.iloc[-1] and not ok.iloc[:-1].any()
    idx = pd.date_range(f"{days[-1].date()} 09:30", periods=3, freq="5min", tz="America/New_York")
    m = to_bar_allow(idx, ok)
    assert m["long"].all() and m["short"].all()
