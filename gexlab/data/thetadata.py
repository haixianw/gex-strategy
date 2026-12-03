"""ThetaData v3 downloader + historical intraday GEX builder.

Needs the Theta Terminal running locally (default http://127.0.0.1:25503/v3) and
an Options STANDARD subscription (first-order greeks / IV history).
Endpoints used (ThetaData v3 docs, checked 2026-12-03):
  /option/history/open_interest      symbol, expiration=*, date=YYYYMMDD
  /option/history/greeks/first_order symbol, expiration=*, date, interval=5m   (one day per request)
  /stock/history/ohlc                symbol, start_date, end_date, interval=5m (<= 1 month per request;
                                     venue 'nqb' needs a stock Standard sub, try venue='utp_cta' otherwise)

Everything is cached under data_cache/thetadata/<SYMBOL>/ so each day downloads once.
NOTE: written from the docs; not yet run against a live Terminal.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

BASE = "http://127.0.0.1:25503/v3"
NY = "America/New_York"
CACHE = Path(__file__).resolve().parents[2] / "data_cache" / "thetadata"


def _get(path: str, params: dict, base: str = BASE, timeout: int = 300) -> pd.DataFrame:
    params = {**params, "format": "csv"}
    r = requests.get(f"{base}{path}", params=params, timeout=timeout)
    if r.status_code == 472 or (r.status_code == 200 and not r.text.strip()):  # no data
        return pd.DataFrame()
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def _cached(name: str, symbol: str, fn) -> pd.DataFrame:
    f = CACHE / symbol / f"{name}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    df = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def open_interest(symbol: str, date: str, max_dte: int = 60) -> pd.DataFrame:
    """OI as of the morning of `date` (reflects previous session close)."""
    return _cached(f"oi_{date}", symbol, lambda: _get(
        "/option/history/open_interest",
        {"symbol": symbol, "expiration": "*", "date": date, "max_dte": max_dte}))


def greeks_intraday(symbol: str, date: str, interval: str = "5m", max_dte: int = 60) -> pd.DataFrame:
    """Per-contract IV / greeks / underlying price every `interval` for one session."""
    return _cached(f"greeks_{interval}_{date}", symbol, lambda: _get(
        "/option/history/greeks/first_order",
        {"symbol": symbol, "expiration": "*", "date": date, "interval": interval, "max_dte": max_dte}))


def stock_bars(symbol: str, start: str, end: str, interval: str = "5m", venue: str = "nqb") -> pd.DataFrame:
    """Stock OHLCV bars; splits the range into <= 1 month chunks. Returns NY-indexed DataFrame."""
    parts = []
    for s, e in _month_chunks(start, end):
        parts.append(_cached(f"ohlc_{interval}_{s}_{e}", symbol, lambda s=s, e=e: _get(
            "/stock/history/ohlc",
            {"symbol": symbol, "start_date": s, "end_date": e, "interval": interval, "venue": venue})))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df.index = pd.to_datetime(df["timestamp"]).dt.tz_localize(NY)
    return df[["open", "high", "low", "close", "volume"]].sort_index()


def _month_chunks(start: str, end: str):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        ce = min(s + pd.offsets.MonthEnd(0), e)
        yield s.strftime("%Y%m%d"), ce.strftime("%Y%m%d")
        s = ce + pd.Timedelta(days=1)


def chain_at(oi: pd.DataFrame, greeks: pd.DataFrame, ts) -> tuple[pd.DataFrame, float]:
    """Build a gexlab-format chain for one intraday timestamp: OI (fixed for the day) + IV at ts."""
    g = greeks[greeks["timestamp"] == ts]
    keys = ["expiration", "strike", "right"]
    m = g[keys + ["implied_vol", "underlying_price"]].merge(
        oi[keys + ["open_interest"]], on=keys, how="inner")
    chain = pd.DataFrame({
        "expiry": pd.to_datetime(m["expiration"]),
        "strike": m["strike"].astype(float),
        "right": m["right"].str.upper().str[0],
        "oi": m["open_interest"],
        "iv": m["implied_vol"],
    })
    spot = float(g["underlying_price"].median())
    return chain, spot


def intraday_gex(symbol: str, date: str, interval: str = "5m", max_dte: int = 60,
                 with_flip: bool = False, sign_model="call_pos_put_neg") -> pd.DataFrame:
    """Net GEX (and optionally Gamma Flip / walls) at each intraday timestamp of one session."""
    from .. import gex

    oi = open_interest(symbol, date, max_dte)
    gk = greeks_intraday(symbol, date, interval, max_dte)
    if oi.empty or gk.empty:
        return pd.DataFrame()
    rows = []
    for ts in sorted(gk["timestamp"].unique()):
        chain, spot = chain_at(oi, gk, ts)
        asof = pd.Timestamp(ts).tz_localize(NY)
        if with_flip:
            s, _, _ = gex.compute(chain, spot, asof, sign_model=sign_model)
            rows.append(s.to_dict())
        else:
            df = gex.prepare_chain(chain, spot, asof)
            v = gex.contract_gex(df, spot, sign_model)
            calls = (df["right"] == "C").to_numpy()
            rows.append({"asof": asof, "spot": spot, "net_gex": v.sum(),
                         "call_gex": v[calls].sum(), "put_gex": v[~calls].sum(), "n_contracts": len(df)})
    return pd.DataFrame(rows).set_index("asof")
