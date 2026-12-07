"""Morning pick for the daily swing rule: which of last night's candidates to buy at the open.

Rule (tested in swing_study section 4 and swing_rank_check.py, 2024-2026, 99 symbols):
  candidates = close > SMA200, RSI(2) < 10, no earnings gap within 5 sessions (last CLOSED session)
  rank       = average of  GEX percentile rank (today's open GEX vs own last 252 days, lower first)
                      and  trend rank (close / SMA200 - 1, higher first)   among today's candidates
  buy the best ones until `--slots` positions are held; each position = equity / slots.
Held positions: pass --held SYM:YYYY-MM-DD (entry date); their SELL signals are printed too.

Run after ~06:45 ET (OI is published ~06:30) with Theta Terminal running:
  python scripts/swing_pick.py --held NVDA:2026-12-03
  python scripts/swing_pick.py --no-gex          # trend rank only (no Theta Terminal)
Today's GEX row is appended to data_cache/daily_gex/<SYM>.csv like premarket_gex.py does.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.swing_live import closed_sessions, evaluate, rank_candidates  # noqa: E402
from gexlab.universe import BROAD, UNIVERSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def open_gex_pct(sym: str, date: str) -> tuple[float, float]:
    """(today's open net GEX in $B, percentile vs own last 252 days incl. today)."""
    from gexlab.data import thetadata as td

    f = ROOT / "data_cache" / "daily_gex" / f"{sym}.csv"
    hist = pd.read_csv(f, index_col="date", parse_dates=True).sort_index() if f.exists() else pd.DataFrame()
    prev = None
    for k in range(1, 6):
        p = (pd.Timestamp(date) - pd.offsets.BDay(k)).strftime("%Y%m%d")
        if not td.eod_greeks(sym, p).empty:
            prev = p
            break
    r = td.daily_open_gex(sym, date, prev) if prev else None
    if not r:
        return np.nan, np.nan
    past = hist[hist.index < pd.Timestamp(date)] if len(hist) else hist
    window = pd.concat([past["net_gex"].iloc[-251:], pd.Series([r["net_gex"]])]) if len(past) else None
    pct = float((window <= r["net_gex"]).mean()) if window is not None and len(window) >= 60 else np.nan
    if f.exists() and pd.Timestamp(date) not in hist.index:
        row = pd.DataFrame([{k: v for k, v in r.items() if k != "date"}], index=[pd.Timestamp(date)])
        row.index.name = "date"
        pd.concat([hist, row]).sort_index().to_csv(f)
    return r["net_gex"] / 1e9, pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", nargs="*", default=[], help="SYMBOL:YYYY-MM-DD (entry date)")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--equity", type=float, default=4000.0)
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--date", default=pd.Timestamp.now(tz="America/New_York").strftime("%Y%m%d"))
    ap.add_argument("--no-gex", action="store_true", help="rank by trend only (no Theta Terminal)")
    a = ap.parse_args()
    etfs = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLF", "XLE", "TLT", "GLD"]
    syms = a.symbols or list(dict.fromkeys(UNIVERSE + etfs + BROAD))
    held = {h.split(":")[0].upper(): pd.Timestamp(h.split(":")[1]) for h in a.held}
    et = earnings.load()
    if et.empty:
        print("WARNING: no earnings table -> run scripts/download_earnings.py (the rule depends on it)")

    rows = []
    for s in sorted(set(syms) | set(held)):
        try:
            d = yahoo.fetch_bars(s, "1d", "2y", regular_hours_only=False)
        except Exception as e:  # noqa: BLE001
            print(f"{s}: {e}")
            continue
        d.index = pd.to_datetime(d.index.date)
        d = closed_sessions(d)
        if len(d) < 210:
            continue
        rows.append(evaluate(s, d, held.get(s), et))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    last = t["date"].max()
    print(f"last closed session: {last}  (if this is not the previous trading day, Yahoo is late)")

    h = t[t["symbol"].isin(held)]
    if len(h):
        print("\n== held positions ==")
        print(h[["symbol", "held_days", "close", "sma5", "rsi2", "next_earn_gap", "action"]].to_string(index=False))
    selling = set(h.loc[h["action"].str.startswith("SELL at open"), "symbol"])
    free = a.slots - (len(held) - len(selling))
    c = t[t["action"] == "BUY at open"].copy()
    skipped = t[t["action"].str.startswith("skip")]
    if len(skipped):
        print(f"\nskipped for earnings: {', '.join(skipped['symbol'])}")
    if c.empty:
        print(f"\nno BUY candidates today. Free slots: {free}")
        return
    if a.no_gex:
        c["gex_$B"], c["gex_pct"] = np.nan, np.nan
    else:
        g = [open_gex_pct(s, a.date) for s in c["symbol"]]
        c["gex_$B"] = [round(x[0], 3) if np.isfinite(x[0]) else np.nan for x in g]
        c["gex_pct"] = [round(x[1], 2) if np.isfinite(x[1]) else np.nan for x in g]
    c = rank_candidates(c)
    alloc = a.equity / a.slots
    c["shares"] = (alloc // c["close"]).astype(int)
    c["pick"] = ""
    c.iloc[:max(free, 0), c.columns.get_loc("pick")] = "BUY"
    print(f"\n== {len(c)} candidates ranked (score 0 = best; GEX pct = vs own last 252 days) ==")
    print(c[["pick", "symbol", "score", "gex_pct", "gex_$B", "trend_pct", "rsi2", "close", "shares",
             "next_earn_gap"]].to_string(index=False))
    log = ROOT / "data_cache" / "live" / "swing_picks.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    out = c.assign(run_date=a.date, free_slots=free)[["run_date", "pick", "symbol", "score", "gex_pct", "gex_$B",
                                                       "trend_pct", "rsi2", "close", "shares", "free_slots"]]
    out.to_csv(log, mode="a", header=not log.exists(), index=False, encoding="utf-8-sig")
    print(f"\n(logged to {log}: forward-test record of every candidate and pick)")
    print(f"\nfree slots at the open: {free} (slots {a.slots}, held {len(held)}, selling at open {len(selling)})")
    print(f"size: ~${alloc:,.0f} per position (shares from last close; use a limit near the open price).")
    print("cash account: money from today's sales settles tomorrow; only buy with settled cash.")


if __name__ == "__main__":
    main()
