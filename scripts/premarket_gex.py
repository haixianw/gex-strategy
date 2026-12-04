"""Pre-market GEX risk sheet (run after ~06:45 ET, Theta Terminal running).

For each symbol: today's open Net GEX (today's OI + previous session's EOD IV),
its percentile vs the symbol's own trailing 252 days, the quintile, Gamma Flip,
Call/Put Wall, the historical range multiple for that quintile, and a suggested
position-size multiplier = 1 / range multiple (so the dollar risk of a typical
move stays about constant). This is a RISK tool: in the 2024-2026 study, low GEX
predicted bigger ranges but not direction (see README).

Range multiples come from data_cache/study/daytype.csv (scripts/gex_daytype_study.py)
per ETF/stock group; the defaults below are that study's 2024-01..2026-12 values.

Usage:
  python scripts/premarket_gex.py                 # today, whole universe
  python scripts/premarket_gex.py 20261207 SPY QQQ
Today's row is also appended to data_cache/daily_gex/<SYM>.csv so the history stays current.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import thetadata as td  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ETFS = {"SPY", "QQQ", "IWM"}
QLABELS = ["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]
DEFAULT_RANGE = {  # mean (day range / previous 20-day mean range), 2024-01..2026-12
    "ETF": [1.288, 1.048, 0.968, 0.931, 0.868],
    "stocks": [1.136, 1.012, 0.997, 0.992, 0.999],
}


def range_table() -> dict:
    f = ROOT / "data_cache" / "study" / "daytype.csv"
    if not f.exists():
        return DEFAULT_RANGE
    t = pd.read_csv(f)
    out = {}
    for grp, g in t.groupby("group"):
        m = g.groupby("Q")["range_rel"].mean()
        out[grp] = [round(float(m.get(q, np.nan)), 3) for q in QLABELS]
    return out


def prev_session(sym: str, date: str) -> str | None:
    d = pd.Timestamp(date)
    for k in range(1, 6):
        p = (d - pd.offsets.BDay(k)).strftime("%Y%m%d")
        if not td.eod_greeks(sym, p).empty:
            return p
    return None


def main():
    args = sys.argv[1:]
    date = args[0] if args and args[0].isdigit() else pd.Timestamp.now(tz="America/New_York").strftime("%Y%m%d")
    syms = [a for a in args if not a.isdigit()] or UNIVERSE
    rt = range_table()
    rows = []
    for s in syms:
        f = ROOT / "data_cache" / "daily_gex" / f"{s}.csv"
        hist = pd.read_csv(f, index_col="date", parse_dates=True).sort_index() if f.exists() else pd.DataFrame()
        prev = prev_session(s, date)
        r = td.daily_open_gex(s, date, prev) if prev else None
        if not r:
            print(f"{s}: no data for {date} yet (OI is published ~06:30 ET; holiday?)")
            continue
        hist = hist[hist.index < pd.Timestamp(date)]
        window = pd.concat([hist["net_gex"].iloc[-251:], pd.Series([r["net_gex"]])]) if len(hist) else None
        pct = float((window <= r["net_gex"]).mean()) if window is not None and len(window) >= 60 else np.nan
        q = int(min(np.ceil(pct * 5), 5)) if np.isfinite(pct) else None
        grp = "ETF" if s in ETFS else "stocks"
        rng = rt[grp][q - 1] if q else np.nan
        rows.append({"symbol": s, "spot": round(r["spot"], 2), "net_gex_$B": round(r["net_gex"] / 1e9, 3),
                     "pct": round(pct, 2), "quintile": QLABELS[q - 1] if q else "?",
                     "flip": r.get("gamma_flip"), "call_wall": r.get("call_wall"), "put_wall": r.get("put_wall"),
                     "exp_range_x": rng, "size_x": round(min(1.0, 1 / rng), 2) if np.isfinite(rng) else np.nan})
        if f.exists() and pd.Timestamp(date) not in hist.index:
            row = pd.DataFrame([{k: v for k, v in r.items() if k != "date"}], index=[pd.Timestamp(date)])
            row.index.name = "date"
            pd.concat([pd.read_csv(f, index_col="date", parse_dates=True), row]).sort_index().to_csv(f)
    if not rows:
        return
    out = pd.DataFrame(rows).sort_values("pct")
    pd.set_option("display.width", 200)
    print(f"\nPre-market GEX {date}  (pct = vs own last 252 days; size_x = suggested size vs normal)")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
