"""Daily swing trading: buy pullbacks inside an uptrend, hold a few days (long only, cash account).

Rule family (classic short-term mean reversion, fixed in advance, not fitted to our data):
  Signal at day t CLOSE : close > SMA(trend)  and  RSI(2) < entry_rsi
  Entry                 : day t+1 OPEN
  Exit signal at close k: close > SMA(5)  (exit="sma5")   or   RSI(2) > 70  (exit="rsi70"),
                          or after max_hold days            -> sell at day k+1 OPEN
  Optional stop         : entry - stop_atr x ATR(14) (checked on daily lows; gaps fill at the open)
  Optional earnings rule: `gap_days` = sessions whose open first reflects an earnings report
                          (gexlab.earnings.gap_days). No entry if a gap day falls in the entry day
                          or the next earn_skip-1 sessions; a held position is sold at the CLOSE of
                          the session before a gap day (reason "earnings").
One position per symbol at a time. Trades are generated per symbol; `portfolio` then decides
which ones a $4,000 cash account could actually take (max positions, T+1 settled cash).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import IBKRProCosts


def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    """Wilder RSI."""
    ch = close.diff()
    up = ch.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_indicators(d: pd.DataFrame, trend: int = 200) -> pd.DataFrame:
    d = d.copy()
    d["sma_trend"] = d["close"].rolling(trend).mean()
    d["sma5"] = d["close"].rolling(5).mean()
    d["rsi2"] = rsi(d["close"], 2)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    return d


def symbol_trades(d: pd.DataFrame, entry_rsi: float = 10, exit: str = "sma5", max_hold: int = 10,
                  stop_atr: float | None = None, trend: int = 200, gap_days=None,
                  earn_skip: int = 5, stop_close_pct: float | None = None) -> pd.DataFrame:
    """stop_close_pct: sell at the next open after a CLOSE more than this fraction below the entry.
    Per-share trades (no sizing, no costs) for one symbol's daily bars.
    Earnings exits are sold at the close of day k but booked with exit_date = k+1 (the gap day),
    so a portfolio frees the slot and the cash no earlier than in reality."""
    d = add_indicators(d, trend)
    gap = d.index.isin(pd.DatetimeIndex(sorted(gap_days))) if gap_days else np.zeros(len(d), bool)
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    sma_t, sma5, r2, atr = (d[k].to_numpy() for k in ("sma_trend", "sma5", "rsi2", "atr"))
    idx = d.index
    rows = []
    i, n = 0, len(d)
    while i < n - 1:
        if not (np.isfinite(sma_t[i]) and np.isfinite(atr[i]) and c[i] > sma_t[i] and r2[i] < entry_rsi):
            i += 1
            continue
        e = i + 1  # entry day
        if gap[e:e + earn_skip].any():
            i += 1
            continue
        entry = o[e]
        stop = entry - stop_atr * atr[i] if stop_atr else np.nan
        exit_px, exit_day, reason = None, None, None
        k = e
        while k < n:
            if stop_atr and l[k] <= stop:  # stop during day k (gap -> open)
                exit_px, exit_day, reason = (o[k] if o[k] < stop and k > e else stop), k, "stop"
                break
            if k + 1 < n and gap[k + 1]:  # earnings before tomorrow's open -> sell today's close
                exit_px, exit_day, reason = c[k], k + 1, "earnings"
                break
            out = (c[k] > sma5[k]) if exit == "sma5" else (r2[k] > 70)
            stopped = stop_close_pct is not None and c[k] <= entry * (1 - stop_close_pct)
            if out or stopped or k - e + 1 >= max_hold:
                if k + 1 < n:
                    exit_px, exit_day = o[k + 1], k + 1
                    reason = "signal" if out else ("stop" if stopped else "time")
                break
            k += 1
        if exit_px is None:  # data ended while holding
            break
        rows.append({"signal_date": idx[i], "entry_date": idx[e], "exit_date": idx[exit_day],
                     "entry": entry, "exit": exit_px, "reason": reason, "rsi2": r2[i],
                     "atr_pct": atr[i] / c[i], "trend_pct": c[i] / sma_t[i] - 1, "hold_days": exit_day - e,
                     "ret": exit_px / entry - 1})
        i = exit_day  # next signal can come from the exit day's close onwards
    return pd.DataFrame(rows)


def portfolio(trades: pd.DataFrame, equity: float = 4000.0, max_pos: int = 2,
              costs: IBKRProCosts | None = None, size_mult: pd.Series | None = None,
              closes: pd.DataFrame | None = None, rank: str = "rsi2", topup: float = 0.0,
              cash_ret: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Take trades in entry-date order (most oversold first) if a slot and settled cash are free.
    Each position = equity / max_pos x size_mult (capped by settled cash). Cash account: sale
    proceeds settle the next business day. Same-day signals are taken in ascending `rank`
    (default rsi2 = most oversold first). topup > 0: after today's entries, leftover settled cash buys
    one more share of today's new positions in rank order (round robin), each capped at
    (1 + topup) x its target size. Returns (taken trades with $ P&L, daily equity)."""
    costs = costs or IBKRProCosts()
    t = trades.sort_values(["entry_date", rank], kind="stable")
    mult = size_mult.reindex(t.index).fillna(1.0) if size_mult is not None else pd.Series(1.0, index=t.index)
    days = pd.DatetimeIndex(sorted(set(t["entry_date"]) | set(t["exit_date"])))
    if closes is not None:  # mark open positions to market every session
        closes = closes.sort_index().ffill()
        days = days.union(closes.index[(closes.index >= days.min()) & (closes.index <= days.max())])
    cash, unsettled = equity, {}  # settle_date -> amount
    open_pos, taken = [], []
    eq_marks = {}
    by_entry = {dt: g for dt, g in t.groupby("entry_date")}
    prev_dt = None
    for dt in days:
        if cash_ret is not None and prev_dt is not None and cash > 0:  # idle settled cash parked in T-bills
            g = cash_ret[(cash_ret.index > prev_dt) & (cash_ret.index <= dt)]
            cash *= float((1 + g).prod())
        prev_dt = dt
        for sd in [s for s in unsettled if s <= dt]:
            cash += unsettled.pop(sd)
        # exits at today's open
        still = []
        for p in open_pos:
            if p["exit_date"] == dt:
                proceeds = p["shares"] * p["exit"] - costs.total(p["shares"], p["exit"], "sell")
                sd = dt + pd.offsets.BDay(1)
                unsettled[sd] = unsettled.get(sd, 0.0) + proceeds
                p["pnl"] = proceeds - p["cost_basis"]
                taken.append(p)
            else:
                still.append(p)
        open_pos = still
        total = cash + sum(unsettled.values()) + sum(p["shares"] * p["entry"] for p in open_pos)
        # entries at today's open
        for j, r in (by_entry.get(dt, pd.DataFrame()).iterrows()):
            if len(open_pos) >= max_pos:
                break
            if any(p["symbol"] == r["symbol"] for p in open_pos):
                continue
            alloc = min(total / max_pos * mult.at[j], cash)
            sh = int(alloc / r["entry"])
            if sh <= 0 or sh * r["entry"] < 300:
                continue
            basis = sh * r["entry"] + costs.total(sh, r["entry"], "buy")
            if basis > cash:
                sh -= 1
                basis = sh * r["entry"] + costs.total(sh, r["entry"], "buy")
                if sh <= 0:
                    continue
            cash -= basis
            open_pos.append({**r.to_dict(), "shares": sh, "cost_basis": basis, "target": total / max_pos * mult.at[j],
                             "costs": costs.total(sh, r["entry"], "buy") + costs.total(sh, r["exit"], "sell")})
        if topup > 0:
            new = [p for p in open_pos if p["entry_date"] == dt]
            added = True
            while new and added:
                added = False
                for p in new:
                    px = p["entry"]
                    extra = px + costs.total(p["shares"] + 1, px, "buy") - costs.total(p["shares"], px, "buy")
                    if extra <= cash and (p["shares"] + 1) * px <= p["target"] * (1 + topup):
                        p["shares"] += 1
                        p["cost_basis"] += extra
                        cash -= extra
                        added = True
            for p in new:
                p["costs"] = costs.total(p["shares"], p["entry"], "buy") + costs.total(p["shares"], p["exit"], "sell")
        if closes is not None and dt in closes.index:
            mv = sum(p["shares"] * closes.at[dt, p["symbol"]] for p in open_pos)
        else:
            mv = sum(p["cost_basis"] for p in open_pos)
        eq_marks[dt] = cash + sum(unsettled.values()) + mv
    tk = pd.DataFrame(taken)
    return tk, pd.Series(eq_marks).sort_index()
