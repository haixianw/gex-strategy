import pandas as pd

from gexlab import intraday


def _oi(*a, **k):
    return pd.DataFrame([{"expiration": "2026-12-18", "strike": s, "right": r, "open_interest": 1000}
                         for s in (90.0, 100.0, 110.0) for r in ("CALL", "PUT")])


def _iv(*a, **k):
    return pd.DataFrame([{"expiration": "2026-12-18", "strike": s, "right": r, "implied_vol": 0.3,
                          "underlying_price": 100.0, "timestamp": "2026-12-07T10:00:00"}
                         for s in (90.0, 100.0, 110.0) for r in ("CALL", "PUT")])


def test_snapshot_falls_back_to_close_iv_and_saves(monkeypatch, tmp_path):
    monkeypatch.setattr(intraday, "DIR", tmp_path)
    monkeypatch.setattr(intraday.td, "open_interest", _oi)
    monkeypatch.setattr(intraday, "_today_iv", lambda *a: pd.DataFrame())
    monkeypatch.setattr(intraday.td, "eod_greeks", _iv)
    now = pd.Timestamp("2026-12-07 10:05", tz="America/New_York")
    row, by_strike = intraday.snapshot("XYZ", spot=101.0, now=now)
    assert row["iv_source"].startswith("close") and row["call_wall"] in (90.0, 100.0, 110.0)
    assert len(by_strike) == 3
    h = intraday.history("XYZ", "20261207")
    assert len(h) == 1 and not intraday.due("XYZ", 30, now + pd.Timedelta(minutes=10))
    assert intraday.due("XYZ", 30, now + pd.Timedelta(minutes=31))
    assert len(intraday.latest_strikes("XYZ", "20261207")) == 3


def test_snapshot_uses_today_iv(monkeypatch, tmp_path):
    monkeypatch.setattr(intraday, "DIR", tmp_path)
    monkeypatch.setattr(intraday.td, "open_interest", _oi)
    monkeypatch.setattr(intraday, "_today_iv", lambda *a: _iv())
    row, _ = intraday.snapshot("XYZ", now=pd.Timestamp("2026-12-07 10:05", tz="America/New_York"), save=False)
    assert row["iv_source"] == "today" and row["spot"] == 100.0


def test_theta_not_connected_is_fast():
    assert intraday.theta_connected(port=1, timeout=0.2) is False
