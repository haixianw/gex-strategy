"""Your own trade journal: open positions and closed trades (data_cache/live/*.csv).

positions.csv : symbol, entry_date, entry_price, shares, note
closed.csv    : symbol, entry_date, entry_price, exit_date, exit_price, shares, pnl, ret_pct, reason, note
"""
from __future__ import annotations

import pandas as pd

from .costs import IBKRProCosts
from .store import LIVE

POS = LIVE / "positions.csv"
SETTINGS = LIVE / "settings.json"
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


def add_to_position(symbol: str, price: float, shares: int) -> None:
    """Add shares to a held position at their average price (used for the cash-parking ETF)."""
    p = positions()
    m = p["symbol"] == symbol
    if not m.any():
        raise ValueError(f"{symbol} is not held")
    i = p.index[m][0]
    old_sh, old_px = int(p.at[i, "shares"]), float(p.at[i, "entry_price"])
    new_sh = old_sh + int(shares)
    p.at[i, "entry_price"] = round((old_sh * old_px + int(shares) * float(price)) / new_sh, 4)
    p.at[i, "shares"] = new_sh
    _write(p, POS)


def close_position(symbol: str, exit_date, exit_price: float, reason: str = "", note: str = "",
                   costs: IBKRProCosts | None = None) -> dict:
    """Move a position to closed.csv; pnl includes estimated IBKR costs both ways."""
    costs = costs or IBKRProCosts()
    if not exit_price or float(exit_price) <= 0:
        raise ValueError("exit price must be > 0")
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


def _settings() -> dict:
    import json
    try:
        return json.loads(SETTINGS.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def setting(key: str, default=None):
    return _settings().get(key, default)


def set_setting(key: str, value) -> None:
    import json
    d = _settings()
    d[key] = value
    LIVE.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(d))


def fix_exit_price(symbol: str, exit_price: float, exit_date=None, costs: IBKRProCosts | None = None) -> dict:
    """Correct the exit price of the latest closed trade of `symbol` (or the one on exit_date); P&L recomputed."""
    costs = costs or IBKRProCosts()
    if float(exit_price) <= 0:
        raise ValueError("exit price must be > 0")
    c = closed()
    m = c["symbol"] == symbol
    if exit_date is not None:
        m &= pd.to_datetime(c["exit_date"]) == pd.Timestamp(exit_date)
    if not m.any():
        raise ValueError(f"no closed trade for {symbol}")
    i = c.index[m][-1]
    sh, e, x = int(c.at[i, "shares"]), float(c.at[i, "entry_price"]), float(exit_price)
    c.at[i, "exit_price"] = x
    c.at[i, "pnl"] = round(sh * (x - e) - costs.total(sh, e, "buy") - costs.total(sh, x, "sell"), 2)
    c.at[i, "ret_pct"] = round((x / e - 1) * 100, 2)
    _write(c, CLOSED)
    return c.loc[i].to_dict()


def capital() -> float:
    """Net money you put in (start + deposits - withdrawals). Default 4000."""
    try:
        return float(setting("capital", 4000.0))
    except (TypeError, ValueError):
        return 4000.0


def set_capital(value: float) -> None:
    set_setting("capital", float(value))


def account(today=None) -> dict:
    """Account as the backtest sizes it: equity = capital + realized P&L (open positions at cost);
    cash = equity - cost of open positions - sale proceeds not settled yet (T+1)."""
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").date())
    c, p = closed(), positions()
    equity = capital() + (float(c["pnl"].sum()) if len(c) else 0.0)
    open_cost = float((p["entry_price"] * p["shares"]).sum()) if len(p) else 0.0
    unsettled = 0.0
    if len(c):
        settle = pd.to_datetime(c["exit_date"]) + pd.offsets.BDay(1)
        m = settle > today
        unsettled = float((c.loc[m, "exit_price"] * c.loc[m, "shares"]).sum())
    return {"capital": capital(), "equity": round(equity, 2), "open_cost": round(open_cost, 2),
            "unsettled": round(unsettled, 2), "cash": round(equity - open_cost - unsettled, 2)}


def picks() -> pd.DataFrame:
    if not PICKS.exists():
        return pd.DataFrame()
    return pd.read_csv(PICKS, encoding="utf-8-sig")
