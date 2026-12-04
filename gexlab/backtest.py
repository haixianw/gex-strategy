"""Intraday bar-by-bar backtester (market or limit-order signals) with an optional regime filter.

Rules (all decisions use only information available at the bar close):
- Signal on bar i (a BOS/CHOCH event from gexlab.structure) -> enter at bar i+1 OPEN.
- Long stop  = last confirmed swing low known at bar i (fallback: low of bar i).
  Short stop = last confirmed swing high known at bar i (fallback: high of bar i).
- Target = entry +/- target_r * risk_per_share (or None for no target).
- If a bar touches both stop and target, assume the STOP filled first (conservative).
- Stops fill at the stop price, or at the bar open if it gaps through.
- Flat by `flat_time` (default 15:55 close), or at the last bar of the session (half days). No new entries after `last_entry_time`.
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
    equity: float = 4_000.0
    risk_per_trade: float = 0.005  # 0.5% of equity per trade
    max_leverage: float = 2.0
    target_r: float | None = 2.0
    events_long: tuple = ("BOS_UP",)
    events_short: tuple = ("BOS_DN",)
    allow_short: bool = True
    min_risk_bps: float = 5.0  # skip trades whose stop is closer than this (bps of price)
    max_trades_per_day: int = 3
    daily_loss_limit: float = 0.015
    first_entry_time: str = "09:30"  # signals before this time are ignored
    last_entry_time: str = "15:30"
    max_position_frac: float = 1.0  # max notional of one position as a fraction of (leveraged) equity
    cash_account: bool = False  # T+1 settlement: total buys per day <= cash settled at the open
    short_via_inverse_etf: bool = False  # short signals executed by BUYING a 1x inverse ETF (SH/PSQ)
    inverse_extra_slippage_bps: float = 2.0  # extra cost per side for the less liquid inverse ETF
    min_position_value: float = 0.0  # skip trades smaller than this ($), e.g. leftover unsettled cash
    use_stop: bool = True  # False: no stop order; size = all allowed cash; exit only at target or flat_time
    breakeven_at_r: float | None = None  # after price reaches +k R (bar high/low), stop -> entry from next bar
    flat_time: str = "15:55"
    costs: IBKRProCosts = field(default_factory=IBKRProCosts)


def structure_signals(bars: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """BOS/CHOCH events -> market orders at the next bar open, stop at the last opposite swing."""
    rows = []
    for t, r in bars[bars["event"] != ""].iterrows():
        if r["event"] in cfg.events_long:
            stop = r["last_swing_low"] if np.isfinite(r["last_swing_low"]) else r["low"]
            rows.append((t, 1, np.nan, stop, r["event"], 1, np.nan))
        elif cfg.allow_short and r["event"] in cfg.events_short:
            stop = r["last_swing_high"] if np.isfinite(r["last_swing_high"]) else r["high"]
            rows.append((t, -1, np.nan, stop, r["event"], 1, np.nan))
    return _signal_frame(rows)


def _signal_frame(rows) -> pd.DataFrame:
    cols = ["time", "dir", "limit", "stop", "signal", "expire_bars", "invalid"]
    return pd.DataFrame(rows, columns=cols).set_index("time")


def run(bars: pd.DataFrame, cfg: BacktestConfig | None = None,
        allow: pd.DataFrame | None = None, signals: pd.DataFrame | None = None
        ) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate one-position-at-a-time intraday trading.

    bars    : OHLC with NY DatetimeIndex (for structure signals: output of detect_structure).
    signals : optional DataFrame indexed by the bar time at which the signal is KNOWN (bar close):
              dir (+1/-1), limit (NaN = market order at next open; else limit price),
              stop, signal (label), expire_bars (limit order lifetime in bars),
              invalid (cancel unfilled order if a bar CLOSES beyond this level; NaN = none),
              optional target (absolute price; NaN/missing = cfg.target_r).
              Defaults to BOS/CHOCH market orders from structure_signals().
    Returns (trades DataFrame, equity curve Series indexed by bar time).
    """
    cfg = cfg or BacktestConfig()
    if signals is None:
        signals = structure_signals(bars, cfg)
    idx = bars.index
    o, h, l, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    if allow is not None:
        allow = allow.reindex(idx).fillna(False)
        allow_long = allow["long"].to_numpy(bool)
        allow_short = allow["short"].to_numpy(bool)
    else:
        allow_long = np.ones(len(bars), bool)
        allow_short = np.ones(len(bars), bool)
    sig_at = {}
    pos_of = {t: i for i, t in enumerate(idx)}
    for t, r in signals.iterrows():
        if t in pos_of:
            sig_at[pos_of[t]] = r  # last signal on a bar wins
    times = idx.strftime("%H:%M")
    dates = idx.date
    last_bar = np.append(dates[1:] != dates[:-1], True)  # last bar of each session (early closes)

    equity = cfg.equity
    eq_curve = np.empty(len(bars))
    trades = []
    pos = None
    order = None
    day = None
    day_start_eq = equity
    day_trades = 0
    day_halted = False
    settled_left = equity

    def _extra(d, sh, px):
        if d == -1 and cfg.short_via_inverse_etf:
            return sh * px * cfg.inverse_extra_slippage_bps / 1e4
        return 0.0

    def close_pos(i, px, reason):
        nonlocal equity, pos
        d, sh = pos["dir"], pos["shares"]
        gross = d * (px - pos["entry"]) * sh
        cost = pos["entry_cost"] + cfg.costs.total(sh, px, "sell" if d == 1 else "buy") + _extra(d, sh, px)
        pnl = gross - cost
        equity += pnl
        trades.append({
            "entry_time": pos["time"], "exit_time": idx[i], "dir": d, "shares": sh,
            "entry": pos["entry"], "exit": px, "stop": pos["stop"], "target": pos["target"],
            "signal": pos["signal"], "reason": reason, "gross": gross, "costs": cost, "pnl": pnl,
            "r_multiple": pnl / (pos["risk_ps"] * sh),
        })
        pos = None

    def open_pos(i, d, entry, stop, sig, tgt_abs=np.nan):
        nonlocal pos, day_trades, settled_left
        risk_ps = (entry - stop) * d
        if risk_ps <= entry * cfg.min_risk_bps / 1e4:
            return False
        if np.isfinite(tgt_abs) and (tgt_abs - entry) * d <= 0:
            return False  # already at/beyond the per-signal target: skip
        lev = 1.0 if (cfg.cash_account or (d == -1 and cfg.short_via_inverse_etf)) else cfg.max_leverage
        cap = equity * lev * cfg.max_position_frac
        if cfg.cash_account:
            cap = min(cap, settled_left)
        sh = int(min(equity * cfg.risk_per_trade / risk_ps, cap / entry)) if cfg.use_stop else int(cap / entry)
        if sh <= 0 or sh * entry < cfg.min_position_value:
            return False
        if cfg.cash_account:
            settled_left -= sh * entry
        if np.isfinite(tgt_abs):  # per-signal absolute target (e.g. Call Wall)
            tgt = tgt_abs
        else:
            tgt = entry + d * cfg.target_r * risk_ps if cfg.target_r else None
        pos = {"dir": d, "shares": sh, "entry": entry, "stop": stop, "target": tgt,
               "risk_ps": risk_ps, "time": idx[i], "signal": sig,
               "entry_cost": cfg.costs.total(sh, entry, "buy" if d == 1 else "sell") + _extra(d, sh, entry)}
        day_trades += 1
        return True

    for i in range(len(bars)):
        if dates[i] != day:
            day, day_start_eq, day_trades, day_halted = dates[i], equity, 0, False
            settled_left = equity  # yesterday's sale proceeds have settled (T+1)
            order = None

        # 1) try to fill a working order on this bar
        filled_by_limit = False
        if order is not None and pos is None:
            d, lim, stop = order["dir"], order["limit"], order["stop"]
            if not np.isfinite(lim):  # market: next open
                open_pos(i, d, o[i], stop, order["signal"], order["target"])
                order = None
            else:
                touched = l[i] <= lim if d == 1 else h[i] >= lim
                if touched:
                    better_open = o[i] <= lim if d == 1 else o[i] >= lim
                    fill = o[i] if better_open else lim
                    filled_by_limit = open_pos(i, d, fill, stop, order["signal"], order["target"]) and not better_open
                    order = None

        # 2) manage open position within this bar
        if pos is not None:
            d = pos["dir"]
            stop_hit = cfg.use_stop and (l[i] <= pos["stop"] if d == 1 else h[i] >= pos["stop"])
            # a limit fill happens mid-bar: we cannot know if the target came after it, so skip target
            tgt_hit = (not filled_by_limit and pos["target"] is not None
                       and (h[i] >= pos["target"] if d == 1 else l[i] <= pos["target"]))
            if stop_hit:
                gap = o[i] < pos["stop"] if d == 1 else o[i] > pos["stop"]
                close_pos(i, o[i] if gap else pos["stop"], "stop")
            elif tgt_hit:
                gap = o[i] > pos["target"] if d == 1 else o[i] < pos["target"]
                close_pos(i, o[i] if gap else pos["target"], "target")
            elif times[i] >= cfg.flat_time or last_bar[i]:
                close_pos(i, c[i], "eod")

        if pos is not None and cfg.breakeven_at_r and not pos.get("be"):
            d = pos["dir"]
            trig = pos["entry"] + d * cfg.breakeven_at_r * pos["risk_ps"]
            if (h[i] >= trig if d == 1 else l[i] <= trig) and not filled_by_limit:
                pos["stop"], pos["be"] = pos["entry"], True

        if equity - day_start_eq <= -cfg.daily_loss_limit * day_start_eq:
            day_halted = True

        # 3) expire / invalidate unfilled limit orders at this bar's close
        if order is not None:
            inv = order["invalid"]
            broken = np.isfinite(inv) and (c[i] < inv if order["dir"] == 1 else c[i] > inv)
            if broken or i >= order["expires_at"] or day_halted or times[i] >= cfg.last_entry_time:
                order = None

        # 4) new signal at this bar's close (newest signal replaces a working order)
        if (pos is None and not day_halted and day_trades < cfg.max_trades_per_day
                and cfg.first_entry_time <= times[i] < cfg.last_entry_time and i in sig_at):
            r = sig_at[i]
            d = int(r["dir"])
            if (d == 1 and allow_long[i]) or (d == -1 and allow_short[i] and cfg.allow_short):
                order = {"dir": d, "limit": float(r["limit"]), "stop": float(r["stop"]),
                         "signal": r["signal"], "invalid": float(r["invalid"]),
                         "target": float(r["target"]) if "target" in r.index else np.nan,
                         "expires_at": i + int(r["expire_bars"])}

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
