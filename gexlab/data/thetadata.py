"""ThetaData v3 downloader + historical intraday GEX builder.

Needs the Theta Terminal running locally (default http://127.0.0.1:25503/v3) and
an Options STANDARD subscription (first-order greeks / IV history).
Endpoints used (ThetaData v3 docs, checked 2026-12-03):
  /option/history/open_interest      symbol, expiration=*, date=YYYYMMDD
  /option/history/greeks/first_order symbol, expiration=*, date, interval=5m   (one day per request)
  /stock/history/ohlc                symbol, start_date, end_date, interval=5m (<= 1 month per request;
                                     venue 'nqb' needs a stock Standard sub, try venue='utp_cta' otherwise)

Everything is cached under data_cache/thetadata/<SYMBOL>/ so each day downloads once.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

BASE = "http://127.0.0.1:25503/v3"
NY = "America/New_York"
CACHE = Path(__file__).resolve().parents[2] / "data_cache" / "thetadata"


def _get(path: str, params: dict, base: str = BASE, timeout: int = 300, retries: int = 3) -> pd.DataFrame:
    """GET with retries: large chains (e.g. NVDA) can time out when the Terminal is busy."""
    import time

    params = {**params, "format": "csv"}
    for attempt in range(retries):
        try:
            r = requests.get(f"{base}{path}", params=params, timeout=timeout * (attempt + 1))
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(15 * (attempt + 1))
                continue
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(15 * (attempt + 1))
    if r.status_code == 472 or (r.status_code == 200 and not r.text.strip()):  # no data
        return pd.DataFrame()
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def _cached(name: str, symbol: str, fn) -> pd.DataFrame:
    f = CACHE / symbol / f"{name}.csv.gz"
    if f.exists():
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:  # cached "no data" day (holiday / before listing)
            return pd.DataFrame()
    df = fn()
    tail = name[-8:]
    if df.empty and tail.isdigit() and pd.Timestamp(tail) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=3):
        return df  # recent day without data yet (OI is published ~06:30 ET): ask again next time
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


def eod_greeks(symbol: str, date: str, max_dte: int = 60) -> pd.DataFrame:
    """End-of-day IV / greeks for every contract on `date` (one day per request)."""
    return _cached(f"eodgreeks_{date}", symbol, lambda: _get(
        "/option/history/greeks/eod",
        {"symbol": symbol, "expiration": "*", "start_date": date, "end_date": date, "max_dte": max_dte}))


def open_chain(symbol: str, date: str, prev_date: str, max_dte: int = 60):
    """(chain, spot) known at the open of `date`: today's OI + previous session's EOD IV and price."""
    oi = open_interest(symbol, date, max_dte)
    eg = eod_greeks(symbol, prev_date, max_dte)
    if oi.empty or eg.empty:
        return None
    keys = ["expiration", "strike", "right"]
    m = eg[keys + ["implied_vol", "underlying_price"]].merge(oi[keys + ["open_interest"]], on=keys)
    chain = pd.DataFrame({"expiry": pd.to_datetime(m["expiration"]), "strike": m["strike"].astype(float),
                          "right": m["right"].str.upper().str[0], "oi": m["open_interest"],
                          "iv": m["implied_vol"]})
    return chain, float(eg["underlying_price"].median())


def daily_open_gex(symbol: str, date: str, prev_date: str, max_dte: int = 60,
                   sign_model="call_pos_put_neg", with_flip: bool = True) -> dict | None:
    """Net GEX known at the OPEN of `date`: today's OI (published ~06:30 ET) combined with
    the previous session's closing IV and price. No intraday data needed, so it is cheap
    enough to compute for a whole stock universe over many years."""
    from .. import gex

    oc = open_chain(symbol, date, prev_date, max_dte)
    if oc is None:
        return None
    chain, spot = oc
    asof = pd.Timestamp(date).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
    if with_flip:
        s, _, _ = gex.compute(chain, spot, asof, sign_model=sign_model)
        d = s.to_dict()
    else:
        df = gex.prepare_chain(chain, spot, asof)
        d = {"asof": asof, "spot": spot, "net_gex": float(gex.contract_gex(df, spot, sign_model).sum())}
    d["date"] = pd.Timestamp(date)
    return d


def daily_gex_history(symbol: str, start: str, end: str, max_dte: int = 60, verbose: bool = True,
                      with_flip: bool = True) -> pd.DataFrame:
    """Daily open-GEX table over a date range (business days; holidays are skipped)."""
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range(pd.Timestamp(start) - pd.Timedelta(days=5), end)]
    rows = []
    prev = None
    for d in days:
        if prev is not None and d >= pd.Timestamp(start).strftime("%Y%m%d"):
            try:
                r = daily_open_gex(symbol, d, prev, max_dte, with_flip=with_flip)
            except Exception as e:  # noqa: BLE001
                r = None
                if verbose:
                    print(f"{symbol} {d}: {e}")
            if r:
                rows.append(r)
                if verbose:
                    print(f"{symbol} {d}: net GEX {r['net_gex']/1e9:+.3f}B")
                prev = d
                continue
        # find the previous session that actually has data
        try:
            if not eod_greeks(symbol, d, max_dte).empty:
                prev = d
        except Exception:  # noqa: BLE001
            pass
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def prefetch_daily(symbol: str, start: str, end: str, max_dte: int = 60, workers: int = 4,
                   verbose: bool = True) -> None:
    """Download (into the cache) OI and EOD greeks for every business day in [start-5d, end],
    using `workers` parallel requests (Options Standard allows 4). Missing days (holidays)
    are cached as empty files so they are not requested again."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    days = [d.strftime("%Y%m%d") for d in pd.bdate_range(pd.Timestamp(start) - pd.Timedelta(days=5), end)]
    jobs = [(open_interest, d) for d in days] + [(eod_greeks, d) for d in days]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, symbol, d, max_dte): (fn.__name__, d) for fn, d in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"  {symbol} {futs[f]}: {e}")
            if verbose and done % 100 == 0:
                print(f"  {symbol}: {done}/{len(jobs)} requests")
