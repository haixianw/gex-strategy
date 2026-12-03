"""Download ThetaData history and build an intraday Net GEX series per session.

Usage: python scripts/build_gex_history.py SPY 20240101 20241231 [--interval 5m --max-dte 60]
Output: data_cache/gex_<SYMBOL>_<interval>.csv  (one row per timestamp; re-runs skip cached days)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import thetadata as td  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--max-dte", type=int, default=60)
    a = ap.parse_args()
    days = pd.bdate_range(a.start, a.end)
    out = Path(__file__).resolve().parents[1] / "data_cache" / f"gex_{a.symbol}_{a.interval}.csv"
    parts = []
    for i, d in enumerate(days, 1):
        ds = d.strftime("%Y%m%d")
        try:
            g = td.intraday_gex(a.symbol, ds, a.interval, a.max_dte)
        except Exception as e:  # holiday / missing data / terminal hiccup
            print(f"{ds}: skipped ({e})")
            continue
        if len(g):
            parts.append(g)
            print(f"[{i}/{len(days)}] {ds}: {len(g)} snapshots, open Net GEX {g['net_gex'].iloc[0]/1e9:+.2f}B")
    if parts:
        pd.concat(parts).to_csv(out)
        print(f"saved -> {out}")


if __name__ == "__main__":
    main()
