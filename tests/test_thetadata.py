import pandas as pd

from gexlab.data import thetadata as td


def fake_get(path, params, **kw):
    strikes = [580.0, 600.0, 620.0]
    if path.endswith("open_interest"):
        return pd.DataFrame([{"symbol": "SPY", "expiration": "2026-12-19", "strike": k, "right": r,
                              "timestamp": "2026-12-01T06:30:00.000", "open_interest": 1000}
                             for k in strikes for r in ("CALL", "PUT")])
    if "greeks" in path:
        rows = []
        for ts, px in (("2026-12-01T09:30:00.000", 600.0), ("2026-12-01T09:35:00.000", 590.0)):
            for k in strikes:
                for r in ("CALL", "PUT"):
                    rows.append({"symbol": "SPY", "expiration": "2026-12-19", "strike": k, "right": r,
                                 "timestamp": ts, "implied_vol": 0.2, "underlying_price": px})
        return pd.DataFrame(rows)
    raise AssertionError(path)


def test_intraday_gex(monkeypatch, tmp_path):
    monkeypatch.setattr(td, "_get", fake_get)
    monkeypatch.setattr(td, "CACHE", tmp_path)
    out = td.intraday_gex("SPY", "20261201")
    assert len(out) == 2
    assert list(out["spot"]) == [600.0, 590.0]
    assert (out["n_contracts"] == 6).all()
    # second call served from cache
    monkeypatch.setattr(td, "_get", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no network")))
    assert len(td.intraday_gex("SPY", "20261201")) == 2


def test_month_chunks():
    assert list(td._month_chunks("20260115", "20260310")) == [
        ("20260115", "20260131"), ("20260201", "20260228"), ("20260301", "20260310")]


def test_empty_day_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(td, "CACHE", tmp_path)
    calls = []
    monkeypatch.setattr(td, "_get", lambda *a, **k: calls.append(1) or pd.DataFrame())
    assert td.open_interest("SPY", "20261225").empty
    assert td.open_interest("SPY", "20261225").empty
    assert len(calls) == 1


def test_get_retries_on_timeout(monkeypatch):
    import requests

    calls = []

    class R:
        status_code = 200
        text = "a,b\n1,2\n"

        def raise_for_status(self):
            pass

    def fake(url, params, timeout):
        calls.append(timeout)
        if len(calls) < 2:
            raise requests.Timeout("slow")
        return R()

    monkeypatch.setattr(td.requests, "get", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    df = td._get("/x", {})
    assert len(calls) == 2 and calls[1] > calls[0] and df.shape == (1, 2)


def test_ibkr_load_bars(monkeypatch, tmp_path):
    from gexlab.data import ibkr
    monkeypatch.setattr(ibkr, "CACHE_BARS", tmp_path)
    (tmp_path / "SPY").mkdir()
    t = pd.date_range("2026-12-01 09:30", periods=3, freq="5min", tz="America/New_York")
    pd.DataFrame({"time": t, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1}).to_csv(
        tmp_path / "SPY" / "202612.csv.gz", index=False)
    df = ibkr.load_bars("SPY", "20261201", "20261201")
    assert len(df) == 3 and str(df.index.tz) == "America/New_York"
