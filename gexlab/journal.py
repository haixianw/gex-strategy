"""Your own trade journal: open positions and closed trades (data_cache/live/*.csv).

positions.csv : symbol, entry_date, entry_price, shares, note
closed.csv    : symbol, entry_date, entry_price, exit_date, exit_price, shares, pnl, ret_pct, reason, note
"""
from __future__ import annotations

import pandas as pd

from .costs import IBKRProCosts
from .store import LIVE

POS = LIVE / "positions.csv"
CLOSED = LIVE / "closed.csv"
PICKS = LIVE / "swing_picks.csv"
POS_COLS = ["symbol", "entry_date", "entry_price", "shares", "note"]
CLOSED_COLS = ["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "shares", "pnl", "ret_pct",
               "reason", "note"]


def _read(f, cols, dates) -> pd.DataFrame:
    if not f.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(f, encoding="utf-8-sig", dtype={"symbol": str, "note": str, "reason": str})
    for c in dates:
        df[c] = pd.to_datetime(df[c])
    return df[cols]


def positions() -> pd.DataFrame:
    return _read(POS, POS_COLS, ["entry_date"])


def closed() -> pd.DataFrame:
    return _read(CLOSED, CLOSED_COLS, ["entry_date", "exit_date"])


def held() -> dict:
    """{symbol: entry_date} for swing_live.evaluate."""
    p = positions()
    return {r.symbol: pd.Timestamp(r.entry_date) for r in p.itertuples()}


def _write(df: pd.DataFrame, f) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in out.columns:
        if c.endswith("_date"):
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out.to_csv(f, index=False, encoding="utf-8-sig")


def add_position(symbol: str, entry_date, entry_price: float, shares: int, note: str = "") -> None:
    p = positions()
    symbol = symbol.upper().strip()
    if symbol in set(p["symbol"]):
        raise ValueError(f"{symbol} is already held (one position per symbol)")
    row = pd.DataFrame([{"symbol": symbol, "entry_date": pd.Timestamp(entry_date), "entry_price": float(entry_price),
                         "shares": int(shares), "note": note}])
    _write(pd.concat([p, row], ignore_index=True) if len(p) else row, POS)


def close_position(symbol: str, exit_date, exit_price: float, reason: str = "", note: str = "",
                   costs: IBKRProCosts | None = None) -> dict:
    """Move a position to closed.csv; pnl includes estimated IBKR costs both ways."""
    costs = costs or IBKRProCosts()
    p = positions()
    m = p["symbol"] == symbol
    if not m.any():
        raise ValueError(f"{symbol} is not held")
    r = p[m].iloc[0]
    sh, e, x = int(r["shares"]), float(r["entry_price"]), float(exit_price)
    pnl = sh * (x - e) - costs.total(sh, e, "buy") - costs.total(sh, x, "sell")
    row = {"symbol": symbol, "entry_date": r["entry_date"], "entry_price": e, "exit_date": pd.Timestamp(exit_date),
           "exit_price": x, "shares": sh, "pnl": round(pnl, 2), "ret_pct": round((x / e - 1) * 100, 2),
           "reason": reason, "note": note or (r["note"] if isinstance(r["note"], str) else "")}
    c = closed()
    _write(pd.concat([c, pd.DataFrame([row])], ignore_index=True) if len(c) else pd.DataFrame([row]), CLOSED)
    _write(p[~m], POS)
    return row


def picks() -> pd.DataFrame:
    if not PICKS.exists():
        return pd.DataFrame()
    return pd.read_csv(PICKS, encoding="utf-8-sig")
