"""The two daily steps of the strategy, used by scripts/swing_signals.py, scripts/swing_pick.py and the dashboard.

evening()  after the close (16:15-21:00 ET): refresh daily bars, evaluate every symbol and every
           held position -> table with action (BUY at open / SELL ... / hold / skip (earnings)).
morning()  before the open: rank the BUY candidates by trend (live rule since 2026-12-10; use_gex=True = old GEX+trend),
           mark BUY for the free slots, log to data_cache/live/swing_picks.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import earnings, journal, store
from .swing_live import closed_sessions, evaluate, rank_candidates
from .universe import ALL, group_of

SLOTS = 3
PARK = "SGOV"  # T-bill ETF that holds the strategy's idle cash while the market filter blocks entries
MARKET_FILTER = True  # no new entries while SPY closed below its SMA200 (10-year test 2026-12-10)


def market_up(now=None) -> bool | None:
    """SPY above its SMA200 at the last CLOSED session (None if SPY bars are missing)."""
    d = store.load_daily("SPY")
    if d.empty:
        return None
    d = closed_sessions(d, now)
    if len(d) < 200:
        return None
    return bool(d["close"].iloc[-1] > d["close"].rolling(200).mean().iloc[-1])


def read_evening(f=None) -> pd.DataFrame:
    """Saved evening table; empty text cells come back as '' (not NaN)."""
    f = f or journal.LIVE / "evening.csv"
    if not f.exists():
        return pd.DataFrame()
    return pd.read_csv(f, dtype={"action": str, "next_earn_gap": str}, keep_default_na=False,
                       na_values={c: [""] for c in ("close", "sma200", "sma5", "rsi2", "trend_pct", "held_days")})


def evening(symbols=ALL, held: dict | None = None, refresh: bool = True, now=None) -> pd.DataFrame:
    held = journal.held() if held is None else held
    held = {k: v for k, v in held.items() if k != PARK}  # the cash parking ETF is not a swing position
    syms = [s for s in dict.fromkeys(list(symbols) + list(held)) if s != PARK]
    if refresh:
        store.update_daily(syms + [PARK], verbose=False)
    et = earnings.load()
    up = market_up(now) if MARKET_FILTER else True
    up = True if up is None else up
    rows = []
    for s in syms:
        d = store.load_daily(s)
        if d.empty:
            continue
        d = closed_sessions(d, now)
        if len(d) < 205:
            continue
        r = evaluate(s, d, held.get(s), et, market_up=up)
        r["group"] = group_of(s)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["market_up"] = up
    if len(out):
        out["action"] = out["action"].fillna("")
        out["next_earn_gap"] = out["next_earn_gap"].fillna("")
    return out


def open_gex(symbol: str, date: str) -> tuple[float, float]:
    """(today's open net GEX in $B, percentile vs own last 252 days incl. today). Appends today's
    row to daily_gex/<SYM>.csv. Needs Theta Terminal."""
    from .data import thetadata as td

    f = store.GEX / f"{symbol}.csv"
    hist = pd.read_csv(f, index_col="date", parse_dates=True).sort_index() if f.exists() else pd.DataFrame()
    prev = None
    for k in range(1, 6):
        p = (pd.Timestamp(date) - pd.offsets.BDay(k)).strftime("%Y%m%d")
        if not td.eod_greeks(symbol, p).empty:
            prev = p
            break
    r = td.daily_open_gex(symbol, date, prev) if prev else None
    if not r:
        return np.nan, np.nan
    past = hist[hist.index < pd.Timestamp(date)] if len(hist) else hist
    window = pd.concat([past["net_gex"].iloc[-251:], pd.Series([r["net_gex"]])]) if len(past) else None
    pct = float((window <= r["net_gex"]).mean()) if window is not None and len(window) >= 60 else np.nan
    if pd.Timestamp(date) not in hist.index:
        row = pd.DataFrame([{k: v for k, v in r.items() if k != "date"}], index=[pd.Timestamp(date)])
        row.index.name = "date"
        store.GEX.mkdir(parents=True, exist_ok=True)
        (pd.concat([hist, row]) if len(hist) else row).sort_index().to_csv(f)
    return r["net_gex"] / 1e9, pct


def morning(ev: pd.DataFrame, date: str | None = None, slots: int = SLOTS, equity: float | None = None,
            use_gex: bool = False, held: dict | None = None, log: bool = True) -> tuple[pd.DataFrame, int]:
    """Rank the BUY candidates of `ev` (output of evening). Returns (ranked candidates, free slots).
    Size like the backtest: each position = equity / slots, capped by settled cash left
    (equity and cash from journal.account() unless `equity` is given)."""
    date = date or pd.Timestamp.now(tz="America/New_York").strftime("%Y%m%d")
    held = journal.held() if held is None else held
    held = {k: v for k, v in held.items() if k != PARK}
    h = ev[ev["symbol"].isin(held)] if len(ev) else ev
    selling = set(h.loc[h["action"].fillna("").str.startswith("SELL at open"), "symbol"]) if len(h) else set()
    free = max(slots - (len(held) - len(selling)), 0)
    c = ev[ev["action"] == "BUY at open"].copy() if len(ev) else pd.DataFrame()
    if c.empty:
        return c, free
    if use_gex:
        g = [open_gex(s, date) for s in c["symbol"]]
        c["gex_$B"] = [round(x[0], 3) if np.isfinite(x[0]) else np.nan for x in g]
        c["gex_pct"] = [round(x[1], 2) if np.isfinite(x[1]) else np.nan for x in g]
    else:
        c["gex_$B"], c["gex_pct"] = np.nan, np.nan
    c = rank_candidates(c, w_gex=0.5 if use_gex else 0.0)  # live rule since 2026-12-10: trend only
    acct = journal.account()
    if equity is None:
        equity, cash = acct["equity"], acct["cash"]
    else:
        cash = equity - acct["open_cost"] - acct["unsettled"]
    per = equity / slots
    c["pick"] = ""
    c["shares"] = (per // c["close"]).astype(int)
    c["alloc"] = 0.0
    left, taken = cash, 0
    for i in range(len(c)):  # same as the backtest: skip what the cash cannot buy (< $300), try the next
        if taken >= free:
            break
        px = float(c["close"].iloc[i])
        alloc = min(per, max(left, 0))
        sh = int(alloc // px)
        c.iloc[i, c.columns.get_loc("shares")] = sh
        if sh > 0 and sh * px >= 300:
            c.iloc[i, c.columns.get_loc("pick")] = "BUY"
            c.iloc[i, c.columns.get_loc("alloc")] = round(alloc, 2)
            left -= sh * px
            taken += 1
    c.attrs.update({"equity": equity, "cash": cash, "per_position": per, "run_date": date})
    if log:
        journal.LIVE.mkdir(parents=True, exist_ok=True)
        out = c.assign(run_date=date, free_slots=free, used_gex=use_gex)[
            ["run_date", "pick", "symbol", "score", "gex_pct", "gex_$B", "trend_pct", "rsi2", "close", "shares",
             "free_slots", "used_gex"]]
        out.to_csv(journal.PICKS, mode="a", header=not journal.PICKS.exists(), index=False, encoding="utf-8-sig")
    return c, free
