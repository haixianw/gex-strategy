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
