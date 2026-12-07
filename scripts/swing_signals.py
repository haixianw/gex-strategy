"""Evening step (run 16:15-21:00 ET): refresh daily bars, then BUY candidates for tomorrow's open
and SELL signals for your positions (from data_cache/live/positions.csv or --held).

  python scripts/swing_signals.py
  python scripts/swing_signals.py --held NVDA:2026-12-03
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import daily, earnings, journal  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", nargs="*", default=None, help="SYMBOL:YYYY-MM-DD (default: positions.csv)")
    ap.add_argument("--symbols", nargs="*", default=ALL)
    ap.add_argument("--no-refresh", action="store_true", help="use cached bars")
    a = ap.parse_args()
    held = ({h.split(":")[0].upper(): pd.Timestamp(h.split(":")[1]) for h in a.held}
            if a.held is not None else journal.held())
    if earnings.load().empty:
        print("WARNING: no earnings table -> python scripts/update_data.py --only earnings")
    ev = daily.evening(a.symbols, held, refresh=not a.no_refresh)
    pd.set_option("display.width", 200)
    print(f"last closed session: {ev['date'].max()}")
    h = ev[ev["symbol"].isin(held)]
    if len(h):
        print("\n== your positions ==")
        print(h[["symbol", "held_days", "close", "sma5", "rsi2", "next_earn_gap", "action"]].to_string(index=False))
    c = ev[ev["action"].fillna("").str.startswith(("BUY", "skip"))].sort_values("rsi2")
    print(f"\n== candidates ({(c['action'] == 'BUY at open').sum()} BUY) ==")
    print(c[["symbol", "group", "close", "rsi2", "trend_pct", "next_earn_gap", "action"]].to_string(index=False)
          if len(c) else "none")
    print("\nTomorrow after ~06:45 ET (Theta Terminal running): python scripts/swing_pick.py")


if __name__ == "__main__":
    main()
