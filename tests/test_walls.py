import numpy as np
import pandas as pd

from gexlab import gex
from gexlab.walls import intraday_levels, wall_signals

NY = "America/New_York"


def _chain(spot=100.0):
    rows = []
    for e in ["2026-12-04", "2026-12-11", "2026-12-18"]:
        for k in np.arange(90, 111, 1.0):
            rows.append((e, k, "C", 1000 + (5000 if k == 105 else 0), 0.2))
            rows.append((e, k, "P", 1000 + (6000 if k == 96 else 0), 0.25))
    return pd.DataFrame(rows, columns=["expiry", "strike", "right", "oi", "iv"]).assign(
        expiry=lambda d: pd.to_datetime(d["expiry"]))


def _bars(prices, day="2026-12-04"):
    idx = pd.date_range(f"{day} 09:30", periods=len(prices), freq="5min", tz=NY)
    p = np.asarray(prices, float)
    return pd.DataFrame({"open": p, "high": p + 0.05, "low": p - 0.05, "close": p, "volume": 1}, index=idx)


def test_intraday_levels_match_snapshot_at_open():
    ch = _chain()
    b = _bars([100.0] * 5)
    lv = intraday_levels(ch, 100.0, b)
    s, _, _ = gex.compute(ch, 100.0, b.index[0])
    assert lv["call_wall"].iloc[0] == s.call_wall
    assert lv["put_wall"].iloc[0] == s.put_wall
    assert abs(lv["net_gex"].iloc[0] / s.net_gex - 1) < 0.05


def test_put_wall_reclaim_signal_and_target():
    prices = [100, 99.5, 99, 98, 97, 96.5, 96.02, 96.1, 96.6, 96.8] + [97] * 20
    b = _bars(prices)
    b.loc[b.index[8], "open"] = 96.3  # green bar closing above the wall
    lv = pd.DataFrame({"put_wall": 96.0, "call_wall": 105.0}, index=b.index)
    sg = wall_signals(b, lv, first="09:30")
    assert len(sg) == 1
    r = sg.iloc[0]
    assert r["target"] == 105.0 and r["stop"] < 96.0 and sg.index[0] == b.index[8]


def test_no_signal_when_day_opens_below_wall():
    b = _bars([95, 95.5, 96.5, 97] + [97] * 20)
    lv = pd.DataFrame({"put_wall": 96.0, "call_wall": 105.0}, index=b.index)
    assert wall_signals(b, lv, first="09:30").empty
