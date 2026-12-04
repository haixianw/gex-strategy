"""Multi-symbol intraday backtest: ONE position at a time across a universe.

At each 5-minute timestamp, every symbol may produce an entry signal (e.g. an FVG
after a BOS). Among the signals allowed by each symbol's filters (structure context
AND GEX regime), the one with the highest `score` (gap size / ATR) becomes the working
order. Fill / stop / target / EOD / cash-settlement rules match gexlab.backtest.run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestConfig


def run_portfolio(bars: dict[str, pd.DataFrame], signals: dict[str, pd.DataFrame],
                  allow: dict[str, pd.DataFrame] | None = None,
                  cfg: BacktestConfig | None = None) -> tuple[pd.DataFrame, pd.Series]:
    cfg = cfg or BacktestConfig()
    allow = allow or {}
    A = {}
    for s, b in bars.items():
        al = allow.get(s)
        al = (al.reindex(b.index).fillna(False) if al is not None
              else pd.DataFrame({"long": True, "short": True}, index=b.index))
        A[s] = {
            "pos": {t: i for i, t in enumerate(b.index)},
            "o": b["open"].to_numpy(), "h": b["high"].to_numpy(),
            "l": b["low"].to_numpy(), "c": b["close"].to_numpy(),
            "al": al["long"].to_numpy(bool), "as": al["short"].to_numpy(bool),
            "last": np.append(b.index.date[1:] != b.index.date[:-1], True),  # last bar of a session
            "sig": {t: r for t, r in signals.get(s, pd.DataFrame()).iterrows()},
        }
    timeline = sorted(set().union(*[b.index for b in bars.values()]))

    equity = cfg.equity
    eq = []
    trades = []
    pos = order = None
    day = None
    day_start_eq = equity
    day_trades = 0
    halted = False
    settled_left = equity

    def extra(d, sh, px):
        return sh * px * cfg.inverse_extra_slippage_bps / 1e4 if (d == -1 and cfg.short_via_inverse_etf) else 0.0

    def close(ts, px, reason):
        nonlocal equity, pos
        d, sh = pos["dir"], pos["shares"]
        gross = d * (px - pos["entry"]) * sh
        cost = pos["entry_cost"] + cfg.costs.total(sh, px, "sell" if d == 1 else "buy") + extra(d, sh, px)
        pnl = gross - cost
        equity += pnl
        trades.append({"symbol": pos["sym"], "entry_time": pos["time"], "exit_time": ts, "dir": d,
                       "shares": sh, "entry": pos["entry"], "exit": px, "stop": pos["stop"],
                       "target": pos["target"], "signal": pos["signal"], "score": pos["score"],
                       "reason": reason, "costs": cost, "pnl": pnl,
                       "r_multiple": pnl / (pos["risk_ps"] * sh)})
        pos = None

    def open_(sym, ts, d, entry, stop, sig, score):
        nonlocal pos, day_trades, settled_left
        risk_ps = (entry - stop) * d
        if risk_ps <= entry * cfg.min_risk_bps / 1e4:
            return False
        lev = 1.0 if (cfg.cash_account or (d == -1 and cfg.short_via_inverse_etf)) else cfg.max_leverage
        cap = equity * lev * cfg.max_position_frac
        if cfg.cash_account:
            cap = min(cap, settled_left)
        sh = int(min(equity * cfg.risk_per_trade / risk_ps, cap / entry)) if cfg.use_stop else int(cap / entry)
        if sh <= 0 or sh * entry < cfg.min_position_value:
            return False
        if cfg.cash_account:
            settled_left -= sh * entry
        tgt = entry + d * cfg.target_r * risk_ps if cfg.target_r else None
        pos = {"sym": sym, "dir": d, "shares": sh, "entry": entry, "stop": stop, "target": tgt,
               "risk_ps": risk_ps, "time": ts, "signal": sig, "score": score,
               "entry_cost": cfg.costs.total(sh, entry, "buy" if d == 1 else "sell") + extra(d, sh, entry)}
        day_trades += 1
        return True

    for ts in timeline:
        hm = ts.strftime("%H:%M")
        if ts.date() != day:
            day, day_start_eq, day_trades, halted = ts.date(), equity, 0, False
            settled_left = equity
            order = None

        limit_fill = False
        if order is not None and pos is None:
            a = A[order["sym"]]
            i = a["pos"].get(ts)
            if i is not None:
                d, lim = order["dir"], order["limit"]
                if not np.isfinite(lim):
                    open_(order["sym"], ts, d, a["o"][i], order["stop"], order["signal"], order["score"])
                    order = None
                elif (a["l"][i] <= lim) if d == 1 else (a["h"][i] >= lim):
                    better = a["o"][i] <= lim if d == 1 else a["o"][i] >= lim
                    ok = open_(order["sym"], ts, d, a["o"][i] if better else lim, order["stop"],
                               order["signal"], order["score"])
                    limit_fill = ok and not better
                    order = None

        if pos is not None:
            a = A[pos["sym"]]
            i = a["pos"].get(ts)
            if i is not None:
                d = pos["dir"]
                stop_hit = cfg.use_stop and (a["l"][i] <= pos["stop"] if d == 1 else a["h"][i] >= pos["stop"])
                tgt_hit = (not limit_fill and pos["target"] is not None and
                           (a["h"][i] >= pos["target"] if d == 1 else a["l"][i] <= pos["target"]))
                if stop_hit:
                    gap = a["o"][i] < pos["stop"] if d == 1 else a["o"][i] > pos["stop"]
                    close(ts, a["o"][i] if gap else pos["stop"], "stop")
                elif tgt_hit:
                    gap = a["o"][i] > pos["target"] if d == 1 else a["o"][i] < pos["target"]
                    close(ts, a["o"][i] if gap else pos["target"], "target")
                elif hm >= cfg.flat_time or a["last"][i]:  # early-close days too
                    close(ts, a["c"][i], "eod")

        if equity - day_start_eq <= -cfg.daily_loss_limit * day_start_eq:
            halted = True

        if order is not None:
            a = A[order["sym"]]
            i = a["pos"].get(ts)
            if i is not None:
                inv = order["invalid"]
                broken = np.isfinite(inv) and (a["c"][i] < inv if order["dir"] == 1 else a["c"][i] > inv)
                order["age"] += 1
                if broken or order["age"] >= order["expire"]:
                    order = None
            if order is not None and (halted or hm >= cfg.last_entry_time):
                order = None

        if (pos is None and not halted and day_trades < cfg.max_trades_per_day
                and cfg.first_entry_time <= hm < cfg.last_entry_time):
            best = None
            for s, a in A.items():
                r = a["sig"].get(ts)
                i = a["pos"].get(ts)
                if r is None or i is None:
                    continue
                d = int(r["dir"])
                if (d == 1 and a["al"][i]) or (d == -1 and a["as"][i] and cfg.allow_short):
                    sc = float(r.get("score", 0.0))
                    if best is None or sc > best[1]:
                        best = (s, sc, r)
            if best is not None and (order is None or best[1] > order["score"]):
                s, sc, r = best
                order = {"sym": s, "dir": int(r["dir"]), "limit": float(r["limit"]), "stop": float(r["stop"]),
                         "signal": r["signal"], "invalid": float(r["invalid"]), "score": sc,
                         "expire": int(r["expire_bars"]), "age": 0}

        mark = equity
        if pos is not None:
            a = A[pos["sym"]]
            i = a["pos"].get(ts)
            if i is not None:
                pos["last"] = a["c"][i]
            mark += pos["dir"] * (pos.get("last", pos["entry"]) - pos["entry"]) * pos["shares"]
        eq.append(mark)

    if pos is not None:
        close(timeline[-1], pos.get("last", pos["entry"]), "end")
        eq[-1] = equity
    return pd.DataFrame(trades), pd.Series(eq, index=pd.DatetimeIndex(timeline), name="equity")
