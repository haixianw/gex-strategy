"""Live helpers: turn the latest completed 5m bar into an alert, and score logged signals.

The scanner (scripts/live_scanner.py) calls `evaluate_latest` every time a 5-minute bar
completes. A signal is exactly strategy v1's setup (FVG after a same-direction BOS/CHOCH),
so the person's take/skip decisions can later be compared with the mechanical rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import strategy_v1 as v1
from .backtest import run
from .structure import detect_structure

INVERSE = {"SPY": "SH", "QQQ": "PSQ", "IWM": "RWM"}
LOG_COLS = ["date", "time", "symbol", "side", "how", "limit", "stop", "target_3R", "invalid",
            "gap_atr", "gex_pct", "net_gex_B", "put_wall", "call_wall", "gamma_flip",
            "taken", "reason", "my_entry", "my_exit", "my_pnl"]


def evaluate_latest(bars: pd.DataFrame, symbol: str, gex: dict | None = None,
                    first: str = "09:45", last: str = "15:30") -> dict | None:
    """bars: today's COMPLETED 5m OHLC bars (NY index). Returns an alert row or None.
    Only setups tradeable in a cash account are returned: longs, and index shorts via SH/PSQ/RWM."""
    if len(bars) < 10:
        return None
    t = bars.index[-1]
    hm = t.strftime("%H:%M")
    if not (first <= hm < last):
        return None
    b = detect_structure(bars, 3, 3)
    sig, allow = v1.signals(b)
    if t not in sig.index:
        return None
    r = sig.loc[[t]].iloc[-1]
    d = int(r["dir"])
    if not bool(allow.loc[t, "long" if d == 1 else "short"]):
        return None
    if d == -1 and symbol not in INVERSE:
        return None
    risk = (r["limit"] - r["stop"]) * d
    gex = gex or {}
    return {
        "date": t.strftime("%Y-%m-%d"), "time": hm, "symbol": symbol,
        "side": "long" if d == 1 else "short",
        "how": f"buy {symbol}" if d == 1 else f"buy {INVERSE[symbol]} (short {symbol})",
        "limit": round(float(r["limit"]), 2), "stop": round(float(r["stop"]), 2),
        "target_3R": round(float(r["limit"] + d * 3 * risk), 2), "invalid": round(float(r["invalid"]), 2),
        "gap_atr": round(float(r["score"]), 2),
        "gex_pct": gex.get("pct"), "net_gex_B": gex.get("net_gex_B"), "put_wall": gex.get("put_wall"),
        "call_wall": gex.get("call_wall"), "gamma_flip": gex.get("gamma_flip"),
        "taken": "", "reason": "", "my_entry": "", "my_exit": "", "my_pnl": "",
    }


def score_signal(day_bars: pd.DataFrame, row: pd.Series) -> dict:
    """Outcome of one logged signal under the v1 rules (limit at gap middle, valid 12 bars,
    stop, 3R target, flat 15:55), using that day's full 5m bars. Returns R before/after costs."""
    t = pd.Timestamp(f"{row['date']} {row['time']}").tz_localize("America/New_York")
    d = 1 if row["side"] == "long" else -1
    sig = pd.DataFrame([{"dir": d, "limit": row["limit"], "stop": row["stop"], "signal": "live",
                         "expire_bars": 12, "invalid": row["invalid"]}], index=pd.DatetimeIndex([t]))
    cfg = v1.config(max_trades_per_day=1, first_entry_time="00:00", last_entry_time="23:59",
                    short_via_inverse_etf=True)
    tr, _ = run(day_bars, cfg, signals=sig)
    if tr.empty:
        return {"filled": False, "rule_R": 0.0, "rule_gross_R": 0.0, "rule_exit": "not filled"}
    x = tr.iloc[0]
    risk = abs(x["entry"] - x["stop"]) * x["shares"]
    return {"filled": True, "rule_R": round(x["pnl"] / risk, 2), "rule_gross_R": round(x["gross"] / risk, 2),
            "rule_exit": x["reason"]}


def gex_info_for_today(gex_csv, date: str) -> dict:
    """Read today's open GEX row (written by scripts/premarket_gex.py) and its percentile."""
    from .regime import trailing_percentile

    try:
        g = pd.read_csv(gex_csv, index_col="date", parse_dates=True).sort_index()
    except FileNotFoundError:
        return {}
    pct = trailing_percentile(g["net_gex"], 252)
    ts = pd.Timestamp(date)
    if ts not in g.index:
        return {}
    r = g.loc[ts]
    f = lambda v: None if pd.isna(v) else round(float(v), 2)  # noqa: E731
    return {"pct": f(pct.loc[ts]), "net_gex_B": round(float(r["net_gex"]) / 1e9, 3),
            "put_wall": f(r.get("put_wall", np.nan)), "call_wall": f(r.get("call_wall", np.nan)),
            "gamma_flip": f(r.get("gamma_flip", np.nan))}
