"""Backtest building blocks shared by the scripts and the dashboard.

Strategy (validated 2024-01..2026-12 on 99 symbols, see README):
  signal at close : close > SMA200 and RSI(2) < 10, no earnings gap within 5 sessions
  entry           : next open;  exit: next open after close > SMA5 or 10 days; sold at the close before earnings
  choice          : among same-day signals, lowest average of (GEX percentile rank, trend rank)
  account         : $4,000 cash, 3 positions, T+1 settlement, IBKR Pro costs
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import earnings, store
from .costs import IBKRProCosts
from .swing import portfolio, symbol_trades
from .universe import group_of

RANKINGS = {  # label -> (column, description)
    "GEX+趋势 1:1": "s_gex_trend",
    "GEX+趋势 1:2": "s_gex_trend_33",
    "GEX+趋势 2:1": "s_gex_trend_67",
    "GEX 最低": "s_gex",
    "趋势最强": "s_trend",
    "最超卖 RSI2": "rsi2",
    "波动最低": "atr_pct",
}
DEFAULT_RANKING = "趋势最强"  # 2026-12-10: 2018-26 test, GEX adds nothing beyond trend


def load_universe(symbols) -> tuple[dict, dict]:
    daily, gex = {}, {}
    for s in symbols:
        d = store.load_daily(s)
        if d.empty:
            continue
        daily[s] = d
        g = store.load_gex(s)
        if len(g):
            gex[s] = g
    return daily, gex


def build_trades(daily: dict, gex: dict, start="2024-01-01", earn_table: pd.DataFrame | None = None,
                 oos="2026-01-01", entry_rsi: float = 10, max_hold: int = 10,
                 market_filter: bool = False, stop_close_pct: float | None = None) -> pd.DataFrame:
    """Every rule trade of every symbol (one position per symbol), with GEX at the entry open
    and the cross-sectional rank scores."""
    parts = []
    for s, d in daily.items():
        gd = earnings.gap_days(earn_table, s) if earn_table is not None and len(earn_table) else None
        t = symbol_trades(d, entry_rsi, "sma5", max_hold, None, 200, gap_days=gd, stop_close_pct=stop_close_pct)
        if len(t):
            parts.append(t.assign(symbol=s, group=group_of(s)))
    if not parts:
        return pd.DataFrame()
    t = pd.concat(parts, ignore_index=True)
    t = t[t["entry_date"] >= pd.Timestamp(start)].reset_index(drop=True)
    spy = daily.get("SPY") if "SPY" in daily else (store.load_daily("SPY") if market_filter else None)
    if market_filter and spy is not None and len(spy):  # enter only if SPY closed above its SMA200 on the signal day
        up = market_up_series(spy).shift(1)
        t = t[up.reindex(t["entry_date"]).astype("boolean").fillna(False).to_numpy(dtype=bool)].reset_index(drop=True)
    pct, net = [], []
    for s, dt in zip(t["symbol"], t["entry_date"]):
        g = gex.get(s)
        ok = g is not None and dt in g.index
        pct.append(g.at[dt, "pct"] if ok else np.nan)
        net.append(g.at[dt, "net_gex"] if ok else np.nan)
    t["pct"] = pct
    t["net_gex"] = net
    t["neg"] = t["net_gex"] < 0
    t["period"] = np.where(t["entry_date"] >= pd.Timestamp(oos), "OOS", "IS")
    return add_rank_scores(t)


def market_up_series(spy: pd.DataFrame, n: int = 200) -> pd.Series:
    """True on sessions where SPY closed above its n-day SMA (the market filter)."""
    c = spy["close"]
    return c > c.rolling(n).mean()


def add_rank_scores(t: pd.DataFrame) -> pd.DataFrame:
    """Per entry day, percentile-rank each candidate (0 = best) and combine."""
    t = t.copy()
    by = t.groupby("entry_date")
    r_gex = by["pct"].rank(pct=True).fillna(1.0)
    r_rsi = by["rsi2"].rank(pct=True)
    r_trend = by["trend_pct"].rank(pct=True, ascending=False)
    t["s_gex"] = r_gex
    t["s_trend"] = r_trend
    t["s_gex_trend"] = (r_gex + r_trend) / 2
    t["s_gex_trend_33"] = r_gex / 3 + r_trend * 2 / 3
    t["s_gex_trend_67"] = r_gex * 2 / 3 + r_trend / 3
    t["s_gex_rsi"] = (r_gex + r_rsi) / 2
    return t


def run(trades: pd.DataFrame, daily: dict, slots: int = 3, ranking: str = DEFAULT_RANKING,
        equity: float = 4000.0, topup: float = 0.0) -> tuple[pd.DataFrame, pd.Series]:
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    col = RANKINGS.get(ranking, ranking)
    return portfolio(trades, equity, slots, closes=closes, rank=col, topup=topup)


def random_runs(trades: pd.DataFrame, daily: dict, slots: int = 3, runs: int = 30, equity: float = 4000.0,
                seed: int = 1, topup: float = 0.0) -> list[pd.Series]:
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    rng = np.random.default_rng(seed)
    t = trades.copy()
    out = []
    for _ in range(runs):
        t["rnd"] = rng.random(len(t))
        out.append(portfolio(t, equity, slots, closes=closes, rank="rnd", topup=topup)[1])
    return out


def per_trade(t: pd.DataFrame, notional: float = 2000.0, costs: IBKRProCosts | None = None) -> dict:
    """Average trade after IBKR costs on a ~notional position."""
    if t.empty:
        return {"n": 0}
    costs = costs or IBKRProCosts()
    sh = (notional / t["entry"]).astype(int).clip(lower=1)
    cost_pct = np.array([(costs.total(s, e, "buy") + costs.total(s, x, "sell")) / (s * e)
                         for s, e, x in zip(sh, t["entry"], t["exit"])])
    net = t["ret"] - cost_pct
    return {"n": len(t), "win%": round((net > 0).mean() * 100, 1),
            "avg_gross%": round(t["ret"].mean() * 100, 3), "avg_cost%": round(cost_pct.mean() * 100, 3),
            "avg_net%": round(net.mean() * 100, 3),
            "t": round(net.mean() / net.std() * np.sqrt(len(net)), 2) if len(net) > 2 else np.nan,
            "avg_win%": round(net[net > 0].mean() * 100, 2) if (net > 0).any() else np.nan,
            "avg_loss%": round(net[net <= 0].mean() * 100, 2) if (net <= 0).any() else np.nan,
            "worst%": round(net.min() * 100, 2), "hold_d": round(t["hold_days"].mean(), 1)}


def year_returns(eq: pd.Series, start_eq: float) -> dict:
    out, prev = {}, start_eq
    for y in sorted(set(eq.index.year)):
        e = eq[eq.index.year == y]
        out[y] = (e.iloc[-1] / prev - 1) * 100
        prev = e.iloc[-1]
    return out


def stats(tk: pd.DataFrame, eq: pd.Series, start_eq: float = 4000.0) -> dict:
    if tk.empty or eq.empty:
        return {"trades": 0}
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = (eq / eq.cummax() - 1).min()
    dr = eq.pct_change().dropna()
    return {"trades": len(tk), "win%": round((tk["pnl"] > 0).mean() * 100, 1),
            "total%": round((eq.iloc[-1] / start_eq - 1) * 100, 1),
            "per_year%": round(((eq.iloc[-1] / start_eq) ** (1 / yrs) - 1) * 100, 1),
            "maxDD%": round(dd * 100, 1),
            "sharpe": round(dr.mean() / dr.std() * np.sqrt(252), 2) if dr.std() > 0 else np.nan,
            "costs$": round(tk["costs"].sum(), 0), "worst$": round(tk["pnl"].min(), 0),
            **{f"{y}%": round(v, 1) for y, v in year_returns(eq, start_eq).items()}}


def utilization(tk: pd.DataFrame, trades: pd.DataFrame, sessions: pd.DatetimeIndex, eq: pd.Series,
                slots: int = 3) -> pd.DataFrame:
    """Per year: how full the portfolio was. A position counts on session d if entry_date <= d < exit_date.
    Also how many BUY signals the rule produced per session (before ranking / free slots)."""
    sessions = pd.DatetimeIndex(sorted(sessions))
    n = pd.Series(0, index=sessions)
    inv = pd.Series(0.0, index=sessions)
    for r in tk.itertuples():
        m = (sessions >= r.entry_date) & (sessions < r.exit_date)
        n[m] += 1
        inv[m] += r.shares * r.entry
    sig = trades.groupby("entry_date").size().reindex(sessions, fill_value=0)
    eqd = eq.reindex(sessions).ffill()
    rows = []
    for y, idx in [(y, sessions[sessions.year == y]) for y in sorted(set(sessions.year))] + [("all", sessions)]:
        k, s = n[idx], sig[idx]
        row = {"year": y, "sessions": len(idx), "avg_positions": round(k.mean(), 2)}
        for j in range(slots + 1):
            row[f"{j} held %"] = round((k == j).mean() * 100, 1)
        row["invested % of equity"] = round((inv[idx] / eqd[idx]).mean() * 100, 1)
        row["days with >=1 signal %"] = round((s > 0).mean() * 100, 1)
        row["signals/day (when any)"] = round(s[s > 0].mean(), 2) if (s > 0).any() else 0.0
        row["free slot & no signal %"] = round(((k < slots) & (s == 0)).mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)
