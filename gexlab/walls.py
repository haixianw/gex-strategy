"""Put Wall / Call Wall levels (open and intraday) and the person's wall trade.

Intraday levels: open interest only changes once a day (it is published before the open),
so intraday GEX moves because spot, time to expiry and IV move. We recompute GEX by strike
at every 5-minute bar close with that bar's spot and the remaining time to expiry, holding
OI and IV at their opening values (sticky-strike IV). This is the same input that most
"real-time GEX" sites have for OI; they additionally re-mark IV.

The person's trade (2026-12-04): long when price comes to the Put Wall, target the Call Wall.
Rule written for the backtest (long only, fits the cash account):
  1. The day opens ABOVE the Put Wall (price comes down to it).
  2. Touch: a bar's low comes within `tol_bps` of the Put Wall (or below it).
  3. Confirm, after the touch:
       "reclaim"   : first green bar that CLOSES back above the Put Wall
       "structure" : first BOS_UP / CHOCH_UP (3/3 swings, close break) after the touch
  4. Enter at the next bar open. Stop = lowest low since the touch - 0.1 x ATR(14).
  5. Target = Call Wall (as known at the signal bar) or a fixed R multiple. Else flat 15:55.
  6. One trade per symbol per day; signals 09:45-15:30.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bs
from .fvg import atr
from .gex import prepare_chain


def intraday_levels(chain: pd.DataFrame, open_spot: float, bars: pd.DataFrame,
                    r: float = 0.04, strike_range: float = 0.25) -> pd.DataFrame:
    """Net GEX, Call Wall, Put Wall at each bar close of ONE session (OI, IV fixed at open)."""
    asof = bars.index[0]
    df = prepare_chain(chain, open_spot, asof, r=r, strike_range=strike_range)
    if df.empty:
        return pd.DataFrame(index=bars.index, columns=["net_gex", "call_wall", "put_wall"], dtype=float)
    k = df["strike"].to_numpy()
    iv = df["iv"].to_numpy()
    oi = df["oi"].to_numpy()
    is_call = (df["right"] == "C").to_numpy()
    sign = np.where(is_call, 1.0, -1.0)
    t0 = df["t"].to_numpy()
    strikes, sidx = np.unique(k, return_inverse=True)
    S = bars["close"].to_numpy()[:, None]
    elapsed = ((bars.index - asof).total_seconds().to_numpy() + 300) / (365.0 * 86400)
    t = np.maximum(t0[None, :] - elapsed[:, None], 1e-6)
    g = bs.gamma(S, k[None, :], t, iv[None, :], r, 0.0)
    gex = sign[None, :] * g * oi[None, :] * 100 * S * S * 0.01
    order = np.argsort(sidx, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(sidx[order])) + 1]
    call_bk = np.add.reduceat(np.where(is_call[None, :], gex, 0.0)[:, order], starts, axis=1)
    put_bk = np.add.reduceat(np.where(~is_call[None, :], gex, 0.0)[:, order], starts, axis=1)
    return pd.DataFrame({
        "net_gex": gex.sum(axis=1),
        "call_wall": strikes[np.abs(call_bk).argmax(axis=1)],
        "put_wall": strikes[np.abs(put_bk).argmax(axis=1)],
    }, index=bars.index)


def wall_signals(bars: pd.DataFrame, levels: pd.DataFrame, confirm: str = "reclaim",
                 target: str = "call_wall", target_r: float = 2.0, tol_bps: float = 10.0,
                 stop_buffer_atr: float = 0.1, level_shift: float = 0.0,
                 first: str = "09:45", last: str = "15:30") -> pd.DataFrame:
    """Signals for the Put Wall bounce. `bars` must have structure columns (detect_structure)
    if confirm="structure". `levels`: put_wall / call_wall per bar (known at that bar's close).
    level_shift: move the Put Wall by this fraction (control test with a non-GEX level)."""
    lv = levels.reindex(bars.index).ffill()
    o, h, l, c = (bars[x].to_numpy() for x in ("open", "high", "low", "close"))
    pw = lv["put_wall"].to_numpy() * (1 + level_shift)
    cw = lv["call_wall"].to_numpy()
    a = atr(bars).to_numpy()
    ev = bars["event"].to_numpy() if "event" in bars else np.full(len(bars), "")
    times = bars.index.strftime("%H:%M")
    dates = bars.index.date
    rows = []
    day, touched, done, low_since, day_open = None, False, False, np.inf, np.nan
    for i in range(len(bars)):
        if dates[i] != day:
            day, touched, done, low_since, day_open = dates[i], False, False, np.inf, o[i]
        if done or not np.isfinite(pw[i]) or not np.isfinite(a[i]):
            continue
        if not day_open > pw[i]:
            continue
        if l[i] <= pw[i] * (1 + tol_bps / 1e4):
            touched = True
        if touched:
            low_since = min(low_since, l[i])
        if not touched or not (first <= times[i] < last):
            continue
        if confirm == "reclaim":
            ok = c[i] > pw[i] and c[i] > o[i]
        else:
            ok = ev[i] in ("BOS_UP", "CHOCH_UP")
        if not ok:
            continue
        stop = low_since - stop_buffer_atr * a[i]
        tgt = cw[i] if target == "call_wall" else np.nan
        if target == "call_wall" and not (np.isfinite(tgt) and tgt > c[i]):
            done = True  # Call Wall not above price: no room to the target, skip the day
            continue
        rows.append((bars.index[i], 1, np.nan, stop, f"putwall_{confirm}", 1, np.nan, tgt))
        done = True
    cols = ["time", "dir", "limit", "stop", "signal", "expire_bars", "invalid", "target"]
    return pd.DataFrame(rows, columns=cols).set_index("time")
