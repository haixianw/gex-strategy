import numpy as np
import pandas as pd

from gexlab.live import score_signal


def test_score_signal_target_hit():
    idx = pd.date_range("2026-12-01 09:30", "2026-12-01 15:55", freq="5min", tz="America/New_York")
    px = np.r_[np.full(20, 100.0), np.linspace(100, 99.6, 3), np.linspace(99.6, 103, len(idx) - 23)]
    bars = pd.DataFrame({"open": px, "high": px + 0.05, "low": px - 0.05, "close": px}, index=idx)
    row = pd.Series({"date": "2026-12-01", "time": "11:05", "side": "long", "limit": 99.8, "stop": 99.3,
                     "invalid": 99.0})
    out = score_signal(bars, row)
    assert out["filled"] and out["rule_exit"] == "target" and out["rule_gross_R"] > 2.5
