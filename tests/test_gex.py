import numpy as np
import pandas as pd
from gexlab import gex

ASOF = pd.Timestamp("2026-12-01 10:00", tz="America/New_York")


def make_chain():
    rows = []
    for k in range(560, 641, 5):
        rows.append({"expiry": "2026-12-19", "strike": float(k), "right": "C", "oi": 1000, "iv": 0.18})
        rows.append({"expiry": "2026-12-19", "strike": float(k), "right": "P", "oi": 1000, "iv": 0.18})
    df = pd.DataFrame(rows)
    df.loc[(df.strike == 620) & (df.right == "C"), "oi"] = 20000  # call wall
    df.loc[(df.strike == 580) & (df.right == "P"), "oi"] = 25000  # put wall
    return df


def test_walls_and_signs():
    s, by_strike, _ = gex.compute(make_chain(), spot=600, asof=ASOF)
    assert s.call_wall == 620
    assert s.put_wall == 580
    assert s.call_gex > 0 and s.put_gex < 0
    assert np.isclose(s.net_gex, s.call_gex + s.put_gex)


def test_flip_between_walls():
    # heavy puts below, heavy calls above -> GEX negative at low prices, positive at high prices
    s, _, prof = gex.compute(make_chain(), spot=600, asof=ASOF)
    assert s.gamma_flip is not None and 580 < s.gamma_flip < 620
    assert prof["net_gex"].iloc[0] < 0 < prof["net_gex"].iloc[-1]


def test_all_short_model_is_negative():
    s, _, _ = gex.compute(make_chain(), spot=600, asof=ASOF, sign_model="all_short")
    assert s.net_gex < 0 and s.call_gex < 0


def test_iv_backed_out_from_quotes():
    from gexlab import bs
    ch = make_chain().drop(columns="iv")
    t = (pd.Timestamp("2026-12-19 16:00", tz="America/New_York") - ASOF).total_seconds() / gex.YEAR_SECONDS
    px = bs.price(600, ch.strike, t, 0.18, ch.right == "C", r=0.04)
    ch["bid"], ch["ask"] = px - 0.01, px + 0.01
    s1, _, _ = gex.compute(ch, spot=600, asof=ASOF)
    s2, _, _ = gex.compute(make_chain(), spot=600, asof=ASOF)
    assert abs(s1.net_gex / s2.net_gex - 1) < 0.05


def test_expired_and_dte_filter():
    ch = make_chain()
    ch.loc[0, "expiry"] = "2026-11-28"
    s, _, _ = gex.compute(ch, spot=600, asof=ASOF, max_dte=30)
    assert s.n_contracts == len(ch) - 1
