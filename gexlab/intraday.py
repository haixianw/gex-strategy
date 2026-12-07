"""Intraday GEX levels (Gamma Flip, Call Wall, Put Wall) for the live chart.

Every snapshot uses today's open interest (published ~06:30 ET, fixed for the day) and the most
recent implied volatility available:
  1. today's intraday IV from ThetaData (greeks history for today, last 30-min stamp), else
  2. the previous session's closing IV (same input as the daily open GEX).
Gamma is recomputed at the current price and time to expiry, so the levels move during the day.
Snapshots are appended to data_cache/intraday/<SYM>_<YYYYMMDD>.csv so the chart can draw how the
levels moved. Needs Theta Terminal running; theta_connected() checks that without waiting.
"""
from __future__ import annotations

import socket

import pandas as pd

from . import gex, store
from .data import thetadata as td

NY = "America/New_York"
DIR = store.CACHE / "intraday"
COLS = ["asof", "spot", "net_gex", "call_gex", "put_gex", "gamma_flip", "call_wall", "put_wall", "iv_source"]


def theta_connected(host: str = "127.0.0.1", port: int = 25503, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _prev_session(symbol: str, date: str, max_dte: int) -> str | None:
    for k in range(1, 6):
        p = (pd.Timestamp(date) - pd.offsets.BDay(k)).strftime("%Y%m%d")
        if not td.eod_greeks(symbol, p, max_dte).empty:
            return p
    return None


def _today_iv(symbol: str, date: str, max_dte: int) -> pd.DataFrame:
    """Latest intraday IV per contract for today (not cached: it changes during the day)."""
    try:
        g = td._get("/option/history/greeks/first_order",
                    {"symbol": symbol, "expiration": "*", "date": date, "interval": "30m", "max_dte": max_dte},
                    timeout=120, retries=1)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    if g.empty or "implied_vol" not in g:
        return pd.DataFrame()
    g = g[g["implied_vol"] > 0]
    if g.empty:
        return g
    last = g["timestamp"].max()
    return g[g["timestamp"] == last]


def snapshot(symbol: str, spot: float | None = None, now: pd.Timestamp | None = None, max_dte: int = 60,
             save: bool = True) -> tuple[dict, pd.DataFrame]:
    """(levels dict, GEX by strike) right now. Raises RuntimeError when data is missing."""
    now = now or pd.Timestamp.now(tz=NY)
    date = now.strftime("%Y%m%d")
    oi = td.open_interest(symbol, date, max_dte)
    if oi.empty:
        raise RuntimeError(f"{symbol}: no open interest for {date} yet (published ~06:30 ET)")
    keys = ["expiration", "strike", "right"]
    iv = _today_iv(symbol, date, max_dte)
    source = "today"
    if iv.empty:
        prev = _prev_session(symbol, date, max_dte)
        if prev is None:
            raise RuntimeError(f"{symbol}: no IV available")
        iv = td.eod_greeks(symbol, prev, max_dte)
        source = f"close {prev}"
    m = iv[keys + ["implied_vol", "underlying_price"]].merge(oi[keys + ["open_interest"]], on=keys)
    chain = pd.DataFrame({"expiry": pd.to_datetime(m["expiration"]), "strike": m["strike"].astype(float),
                          "right": m["right"].str.upper().str[0], "oi": m["open_interest"], "iv": m["implied_vol"]})
    spot = float(spot) if spot else float(iv["underlying_price"].median())
    s, by_strike, _ = gex.compute(chain, spot, now)
    row = s.to_dict()
    row["asof"] = now.tz_convert(NY).strftime("%Y-%m-%d %H:%M")
    row["iv_source"] = source
    row = {k: row.get(k) for k in COLS}
    if save:
        DIR.mkdir(parents=True, exist_ok=True)
        f = DIR / f"{symbol}_{date}.csv"
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
        by_strike.assign(asof=row["asof"]).to_csv(DIR / f"{symbol}_{date}_strikes.csv", index=False)
    return row, by_strike


def latest_strikes(symbol: str, date: str | None = None) -> pd.DataFrame:
    date = date or pd.Timestamp.now(tz=NY).strftime("%Y%m%d")
    f = DIR / f"{symbol}_{date}_strikes.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def market_open(now: pd.Timestamp | None = None) -> bool:
    now = now or pd.Timestamp.now(tz=NY)
    m = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 30 <= m <= 16 * 60


def history(symbol: str, date: str | None = None) -> pd.DataFrame:
    date = date or pd.Timestamp.now(tz=NY).strftime("%Y%m%d")
    f = DIR / f"{symbol}_{date}.csv"
    if not f.exists():
        return pd.DataFrame(columns=COLS)
    h = pd.read_csv(f)
    h["asof"] = pd.to_datetime(h["asof"]).dt.tz_localize(NY)
    return h.sort_values("asof")


def due(symbol: str, every_min: int = 30, now: pd.Timestamp | None = None) -> bool:
    """True if the last snapshot today is older than `every_min` minutes (or there is none)."""
    now = now or pd.Timestamp.now(tz=NY)
    h = history(symbol, now.strftime("%Y%m%d"))
    return h.empty or (now - h["asof"].iloc[-1]) >= pd.Timedelta(minutes=every_min)


def live_bars(symbol: str, days: int = 1, extended: bool = False) -> pd.DataFrame:
    """5-minute bars from Yahoo (free, near real time). extended=True keeps pre/after/overnight hours."""
    from .data import yahoo

    b = yahoo.fetch_bars(symbol, "5m", f"{max(days, 1)}d", regular_hours_only=not extended, prepost=extended)
    return b[~b.index.duplicated(keep="last")]


