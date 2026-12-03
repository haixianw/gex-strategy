"""Free 15-minute-delayed option chain from CBOE's public JSON (good for checking the engine).

Note: CBOE's CDN blocks many cloud/datacenter IPs; run this from your own computer.
"""
from __future__ import annotations

import re

import pandas as pd
import requests

URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
_SYM = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def parse(payload: dict) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    data = payload["data"]
    rows = []
    for o in data["options"]:
        m = _SYM.match(o["option"])
        if not m:
            continue
        _, ymd, right, strike = m.groups()
        rows.append({
            "expiry": pd.Timestamp("20" + ymd),
            "right": right,
            "strike": int(strike) / 1000.0,
            "oi": o.get("open_interest", 0) or 0,
            "iv": o.get("iv") or float("nan"),
            "bid": o.get("bid"),
            "ask": o.get("ask"),
            "volume": o.get("volume"),
            "vendor_gamma": o.get("gamma"),
        })
    chain = pd.DataFrame(rows)
    spot = float(data.get("current_price") or data.get("close"))
    ts = pd.Timestamp(payload.get("timestamp") or pd.Timestamp.now(tz="America/New_York"))
    if ts.tz is None:
        ts = ts.tz_localize("America/New_York")
    return chain, spot, ts


def fetch(symbol: str = "SPY") -> tuple[pd.DataFrame, float, pd.Timestamp]:
    r = requests.get(URL.format(symbol=symbol.upper()), headers=HEADERS, timeout=30)
    if r.status_code == 403:
        raise RuntimeError("CBOE refused the request (HTTP 403, bot protection). "
                           "Use --source ibkr instead.")
    r.raise_for_status()
    return parse(r.json())
