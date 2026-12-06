"""Option chain (OI + model IV) from Interactive Brokers via TWS / IB Gateway.

Requirements
- TWS or IB Gateway running, with API enabled:
  TWS > Settings > API > Settings: tick "Enable ActiveX and Socket Clients",
  tick "Read-Only API" (recommended while we only read data), note the socket port
  (TWS live 7496, TWS paper 7497, Gateway live 4001, Gateway paper 4002).
- US options market data subscription (OPRA) for real-time; without it use
  market_data_type=3 (delayed) where available.
- pip install ib_async

IBKR limits simultaneous market-data lines (typically ~100), so contracts are
requested in batches. A full SPY chain within +/-10% and 60 DTE is a few
thousand contracts, which takes a few minutes; narrow max_dte / strike_range
for faster snapshots.
"""
from __future__ import annotations

import math
import time

import pandas as pd

NY = "America/New_York"


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def fetch_chain(symbol: str = "SPY", host: str = "127.0.0.1", port: int = 7497, client_id: int = 17,
                max_dte: int = 30, strike_range: float = 0.08, batch: int = 80, wait: float = 4.0,
                market_data_type: int = 1, verbose: bool = True):
    """Return (chain DataFrame, spot, asof) in the format gexlab.gex expects."""
    from ib_async import IB, Option, Stock

    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=15)
    try:
        ib.reqMarketDataType(market_data_type)
        stk = Stock(symbol, "SMART", "USD")
        ib.qualifyContracts(stk)
        t = ib.reqMktData(stk, "", False, False)
        for _ in range(20):
            ib.sleep(0.5)
            spot = _num(t.marketPrice()) or _num(t.last) or _num(t.close)
            if spot:
                break
        ib.cancelMktData(stk)
        if not spot:
            raise RuntimeError(f"no price for {symbol}; check market data subscription / market_data_type")

        params = ib.reqSecDefOptParams(stk.symbol, "", stk.secType, stk.conId)
        p = next((x for x in params if x.exchange == "SMART"), params[0])
        today = pd.Timestamp.now(tz=NY).normalize().tz_localize(None)
        expiries = sorted(e for e in p.expirations
                          if 0 <= (pd.Timestamp(e) - today).days <= max_dte)
        strikes = sorted(k for k in p.strikes if abs(k / spot - 1) <= strike_range)
        contracts = [Option(symbol, e, k, r, "SMART", tradingClass=p.tradingClass, currency="USD")
                     for e in expiries for k in strikes for r in ("C", "P")]
        contracts = [c for c in ib.qualifyContracts(*contracts) if c and c.conId]
        if verbose:
            print(f"{symbol} spot {spot:.2f}: {len(expiries)} expiries, {len(strikes)} strikes, "
                  f"{len(contracts)} contracts; fetching in batches of {batch} ...")

        rows = []
        for i in range(0, len(contracts), batch):
            chunk = contracts[i:i + batch]
            tickers = [ib.reqMktData(c, "100,101,106", False, False) for c in chunk]
            ib.sleep(wait)
            for c, tk in zip(chunk, tickers):
                g = tk.modelGreeks
                oi = tk.callOpenInterest if c.right == "C" else tk.putOpenInterest
                rows.append({
                    "expiry": pd.Timestamp(c.lastTradeDateOrContractMonth),
                    "strike": c.strike,
                    "right": c.right,
                    "oi": _num(oi) or 0,
                    "iv": _num(g.impliedVol) if g else None,
                    "bid": _num(tk.bid),
                    "ask": _num(tk.ask),
                    "vendor_gamma": _num(g.gamma) if g else None,
                })
                ib.cancelMktData(c)
            if verbose:
                print(f"  {min(i + batch, len(contracts))}/{len(contracts)}")
        chain = pd.DataFrame(rows)
        chain["iv"] = pd.to_numeric(chain["iv"], errors="coerce")
        return chain, float(spot), pd.Timestamp.now(tz=NY)
    finally:
        ib.disconnect()


CACHE_BARS = __import__("pathlib").Path(__file__).resolve().parents[2] / "data_cache" / "ibkr_bars"


def download_bars(symbols, start: str, end: str, host: str = "127.0.0.1", port: int = 7496,
                  client_id: int = 18, bar_size: str = "5 mins", pause: float = 11.0, verbose: bool = True):
    """Download regular-hours 5-minute TRADES bars month by month into data_cache/ibkr_bars/<SYM>/<YYYYMM>.csv.gz.

    Duration is 35 D (not "1 M", which drops the 1st of 31-day months); rows are then cut to the month.
    IBKR pacing: ~60 historical requests per 10 minutes, so we pause ~11 s between requests.
    Months already cached are skipped (the current month is always refreshed).
    """
    from ib_async import IB, Stock

    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    this_month = pd.Timestamp.now(tz=NY).tz_localize(None).to_period("M")
    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=15)
    try:
        for sym in symbols:
            stk = Stock(sym, "SMART", "USD")
            ib.qualifyContracts(stk)
            for m in months:
                f = CACHE_BARS / sym / f"{m.strftime('%Y%m')}.csv.gz"
                if f.exists() and m != this_month:
                    continue
                end_dt = min(m.end_time.tz_localize(NY), pd.Timestamp.now(tz=NY))
                bars = ib.reqHistoricalData(stk, end_dt.strftime("%Y%m%d %H:%M:%S US/Eastern"), "35 D",
                                            bar_size, "TRADES", useRTH=True, formatDate=2, timeout=120)
                df = pd.DataFrame([{"time": b.date, "open": b.open, "high": b.high, "low": b.low,
                                    "close": b.close, "volume": b.volume} for b in bars])
                if len(df):
                    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(NY)
                    df = df[df["time"].dt.tz_localize(None).dt.to_period("M") == m]
                f.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(f, index=False)
                if verbose:
                    print(f"{sym} {m}: {len(df)} bars")
                ib.sleep(pause)
    finally:
        ib.disconnect()


CACHE_DAILY = CACHE_BARS.parent / "ibkr_daily"


def download_daily(symbols, duration: str = "4 Y", host: str = "127.0.0.1", port: int = 7496,
                   client_id: int = 19, pause: float = 11.0, verbose: bool = True):
    """Regular-hours daily TRADES bars, one request per symbol -> data_cache/ibkr_daily/<SYM>.csv.
    Much faster than 5-minute bars (enough for the daily swing study)."""
    from ib_async import IB, Stock

    CACHE_DAILY.mkdir(parents=True, exist_ok=True)
    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=15)
    try:
        for sym in symbols:
            stk = Stock(sym, "SMART", "USD")
            ib.qualifyContracts(stk)
            bars = ib.reqHistoricalData(stk, "", duration, "1 day", "TRADES", useRTH=True,
                                        formatDate=1, timeout=120)
            df = pd.DataFrame([{"date": pd.Timestamp(b.date), "open": b.open, "high": b.high, "low": b.low,
                                "close": b.close, "volume": b.volume} for b in bars])
            df.to_csv(CACHE_DAILY / f"{sym}.csv", index=False)
            if verbose:
                print(f"{sym}: {len(df)} days" + (f" ({df['date'].iloc[0]:%Y-%m-%d} .. {df['date'].iloc[-1]:%Y-%m-%d})" if len(df) else ""))
            ib.sleep(pause)
    finally:
        ib.disconnect()


def load_daily(symbol: str) -> pd.DataFrame:
    f = CACHE_DAILY / f"{symbol}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
    df.index = pd.to_datetime(df.index).normalize()
    return df[~df.index.duplicated()]


def load_bars(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read cached IBKR bars (NY-indexed OHLCV, regular hours)."""
    files = sorted((CACHE_BARS / symbol).glob("*.csv.gz"))
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            continue
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_convert(NY)
    df = df[~df.index.duplicated()].sort_index()
    if start:
        df = df[df.index >= pd.Timestamp(start).tz_localize(NY)]
    if end:
        df = df[df.index < pd.Timestamp(end).tz_localize(NY) + pd.Timedelta(days=1)]
    return df.between_time("09:30", "15:55")
