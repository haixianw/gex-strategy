"""Intraday bars from Yahoo Finance chart API (5m bars: last ~60 days only). For research prototyping."""
from __future__ import annotations

import pandas as pd
import requests

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


def fetch_bars(symbol: str = "SPY", interval: str = "5m", range_: str = "60d",
               regular_hours_only: bool = True, prepost: bool = False) -> pd.DataFrame:
    params = {"interval": interval, "range": range_}
    if prepost:
        params["includePrePost"] = "true"
    r = requests.get(URL.format(symbol=symbol), params=params,
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")}, index=idx).dropna()
    if regular_hours_only:
        df = df.between_time("09:30", "15:55")
    return df
