"""Intraday bar-by-bar backtester for structure-break entries with an optional regime filter.

Rules (all decisions use only information available at the bar close):
- Signal on bar i (a BOS/CHOCH event from gexlab.structure) -> enter at bar i+1 OPEN.
- Long stop  = last confirmed swing low known at bar i (fallback: low of bar i).
  Short stop = last confirmed swing high known at bar i (fallback: high of bar i).
- Target = entry +/- target_r * risk_per_share (or None for no target).
- If a bar touches both stop and target, assume the STOP filled first (conservative).
- Stops fill at the stop price, or at the bar open if it gaps through.
- Flat by `flat_time` (default 15:55 close). No new entries after `last_entry_time`.
- One position at a time; max trades per day; stop trading for the day after
  `daily_loss_limit` (fraction of start-of-day equity) is hit.
- Size = floor(equity * risk_per_trade / risk_per_share), capped by equity * max_leverage / price.

Regime filter: pass `allow` as a DataFrame aligned to bars with boolean columns
`long` and `short` (True = entries allowed). This is where the GEX regime plugs in,
e.g. allow long/short only when Net GEX is below its 20th percentile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import IBKRProCosts


@dataclass
class BacktestConfig:
    equity: float = 25_000.0
    risk_per_trade: float = 0.005  # 0.5% of equity per trade
    max_leverage: float = 2.0
    target_r: float | None = 2.0
    events_long: tuple = ("BOS_UP",)
    events_short: tuple = ("BOS_DN",)
    allow_short: bool = True
    min_risk_bps: float = 5.0  # skip trades whose stop is closer than this (bps of price)
    max_trades_per_day: int = 3
    daily_loss_limit: float = 0.015
    last_entry_time: str = "15:30"
    flat_time: str = "15:55"
    costs: IBKRProCosts = field(default_factory=IBKRProCosts)


def run(bars: pd.DataFrame, cfg: BacktestConfig | None = None,
        allow: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """bars: output of structure.detect_structure (DatetimeIndex, NY time).

    Returns (trades DataFrame, equity curve Series indexed by bar time).
    """
    cfg = cfg or BacktestConfig()
    idx = bars.index
    o, h, l, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    ev = bars["event"].to_numpy()
    sw_hi = bars["last_swing_high"].to_numpy()
    sw_lo = bars["last_swing_low"].to_numpy()
    if allow is not None:
        allow = allow.reindex(idx).fillna(False)
        allow_long = allow["long"].to_numpy(bool)
        allow_short = allow["short"].to_numpy(bool)
    else:
        allow_long = np.ones(len(bars), bool)
        allow_short = np.ones(len(bars), bool)
    times = idx.strftime("%H:%M")
    dates = idx.date

    equity = cfg.equity
    eq_curve = np.empty(len(bars))
    trades = []
    pos = None  # dict for open position
    pending = None  # (direction, stop) to enter next bar
    day = None
    day_start_eq = equity
    day_trades = 0
    day_halted = False

    def close_pos(i, px, reason):
        nonlocal equity, pos
        d, sh = pos["dir"], pos["shares"]
        gross = d * (px - pos["entry"]) * sh
        cost = pos["entry_cost"] + cfg.costs.total(sh, px, "sell" if d == 1 else "buy")
        pnl = gross - cost
        equity += pnl
        trades.append({
            "entry_time": pos["time"], "exit_time": idx[i], "dir": d, "shares": sh,
            "entry": pos["entry"], "exit": px, "stop": pos["stop"], "target": pos["target"],
            "signal": pos["signal"], "reason": reason, "gross": gross, "costs": cost, "pnl": pnl,
            "r_multiple": pnl / (pos["risk_ps"] * sh),
        })
        pos = None

    for i in range(len(bars)):
        if dates[i] != day:
            day, day_start_eq, day_trades, day_halted = dates[i], equity, 0, False
            pending = None

        # 1) fill pending entry at this bar's open
        if pending is not None and pos is None:
            d, stop, sig = pending
            entry = o[i]
            risk_ps = (entry - stop) * d
            if risk_ps > entry * cfg.min_risk_bps / 1e4:
                sh = int(min(equity * cfg.risk_per_trade / risk_ps, equity * cfg.max_leverage / entry))
                if sh > 0:
                    tgt = entry + d * cfg.target_r * risk_ps if cfg.target_r else None
                    pos = {"dir": d, "shares": sh, "entry": entry, "stop": stop, "target": tgt,
                           "risk_ps": risk_ps, "time": idx[i], "signal": sig,
                           "entry_cost": cfg.costs.total(sh, entry, "buy" if d == 1 else "sell")}
                    day_trades += 1
        pending = None

        # 2) manage open position within this bar
        if pos is not None:
            d = pos["dir"]
            stop_hit = l[i] <= pos["stop"] if d == 1 else h[i] >= pos["stop"]
            tgt_hit = pos["target"] is not None and (h[i] >= pos["target"] if d == 1 else l[i] <= pos["target"])
            if stop_hit:
                gap = o[i] < pos["stop"] if d == 1 else o[i] > pos["stop"]
                close_pos(i, o[i] if gap else pos["stop"], "stop")
            elif tgt_hit:
                gap = o[i] > pos["target"] if d == 1 else o[i] < pos["target"]
                close_pos(i, o[i] if gap else pos["target"], "target")
            elif times[i] >= cfg.flat_time:
                close_pos(i, c[i], "eod")

        if equity - day_start_eq <= -cfg.daily_loss_limit * day_start_eq:
            day_halted = True

        # 3) new signal at this bar's close -> enter next bar
        if (pos is None and not day_halted and day_trades < cfg.max_trades_per_day
                and times[i] < cfg.last_entry_time and ev[i]):
            if ev[i] in cfg.events_long and allow_long[i]:
                stop = sw_lo[i] if np.isfinite(sw_lo[i]) else l[i]
                pending = (1, stop, ev[i])
            elif cfg.allow_short and ev[i] in cfg.events_short and allow_short[i]:
                stop = sw_hi[i] if np.isfinite(sw_hi[i]) else h[i]
                pending = (-1, stop, ev[i])

        mark = equity
        if pos is not None:
            mark += pos["dir"] * (c[i] - pos["entry"]) * pos["shares"]
        eq_curve[i] = mark

    if pos is not None:
        close_pos(len(bars) - 1, c[-1], "end")
        eq_curve[-1] = equity
    return pd.DataFrame(trades), pd.Series(eq_curve, index=idx, name="equity")


def stats(trades: pd.DataFrame, equity: pd.Series, start_equity: float) -> dict:
    if trades.empty:
        return {"trades": 0}
    daily = equity.groupby(equity.index.date).last()
    rets = daily.pct_change().fillna(daily.iloc[0] / start_equity - 1)
    dd = equity / equity.cummax() - 1
    wins = trades["pnl"] > 0
    gross_win = trades.loc[wins, "pnl"].sum()
    gross_loss = -trades.loc[~wins, "pnl"].sum()
    return {
        "trades": len(trades),
        "win_rate": round(wins.mean(), 3),
        "avg_R": round(trades["r_multiple"].mean(), 3),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else np.inf,
        "total_return_%": round((equity.iloc[-1] / start_equity - 1) * 100, 2),
        "max_drawdown_%": round(dd.min() * 100, 2),
        "sharpe_daily_ann": round(rets.mean() / rets.std() * np.sqrt(252), 2) if rets.std() > 0 else np.nan,
        "costs_$": round(trades["costs"].sum(), 2),
        "exit_reasons": trades["reason"].value_counts().to_dict(),
    }
