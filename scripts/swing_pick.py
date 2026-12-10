"""Morning step (after ~06:45 ET, Theta Terminal running): rank last night's candidates by
GEX percentile + trend and mark which to BUY at the open for the free slots (default 3).

  python scripts/swing_pick.py
  python scripts/swing_pick.py                     # trend ranking (live rule), no Theta Terminal needed
  python scripts/swing_pick.py --gex               # old GEX + trend ranking (needs Theta Terminal)
Every candidate and pick is logged to data_cache/live/swing_picks.csv (forward test).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import daily, journal  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", nargs="*", default=None, help="SYMBOL:YYYY-MM-DD (default: positions.csv)")
    ap.add_argument("--slots", type=int, default=daily.SLOTS)
    ap.add_argument("--equity", type=float, default=None, help="default: capital + realized P&L from the journal")
    ap.add_argument("--gex", action="store_true", help="old GEX + trend ranking (needs Theta Terminal)")
    ap.add_argument("--no-refresh", action="store_true", help="use cached bars")
    a = ap.parse_args()
    held = ({h.split(":")[0].upper(): pd.Timestamp(h.split(":")[1]) for h in a.held}
            if a.held is not None else journal.held())
    ev = daily.evening(ALL, held, refresh=not a.no_refresh)
    c, free = daily.morning(ev, slots=a.slots, equity=a.equity, use_gex=a.gex, held=held)
    pd.set_option("display.width", 220)
    print(f"last closed session: {ev['date'].max()}   free slots at the open: {free}")
    h = ev[ev["symbol"].isin(held)]
    if len(h):
        print("\n== your positions ==")
        print(h[["symbol", "held_days", "close", "sma5", "next_earn_gap", "action"]].to_string(index=False))
    if c.empty:
        print("\nno BUY candidates today")
        return
    print("\n== candidates ranked (score 0 = best) ==")
    print(c[["pick", "symbol", "score", "gex_pct", "gex_$B", "trend_pct", "rsi2", "close", "shares",
             "next_earn_gap"]].to_string(index=False))
    print(f"\naccount ${c.attrs['equity']:,.0f}, settled cash ${c.attrs['cash']:,.0f} -> "
          f"~${c.attrs['per_position']:,.0f} per position; limit order near the open.")


if __name__ == "__main__":
    main()
