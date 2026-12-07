"""Daily swing signals after the close (the rule tested in scripts/swing_study.py).

BUY  tomorrow at the open : close > SMA200 and RSI(2) < 10 today
SELL tomorrow at the open : a held symbol closed above its SMA5 today, or has been held 10 days
Earnings rule (if data_cache/earnings/earnings.csv exists, from scripts/download_earnings.py):
  no BUY when a report's gap day is within the next 5 sessions; a held symbol whose report gap
  is the session after tomorrow -> SELL tomorrow before the close.
Data: Yahoo daily bars (no TWS needed). Run after 16:15 ET; bars of sessions not yet closed are dropped.

  python scripts/swing_signals.py                         # default: the 9 ETFs
  python scripts/swing_signals.py --held SPY:2026-12-03 QQQ:2026-12-04
  python scripts/swing_signals.py --symbols SPY QQQ NVDA
  python scripts/swing_signals.py --stocks --broad         # 49 hot + 50 broad large caps
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.swing_live import closed_sessions, evaluate  # noqa: E402
from gexlab.universe import BROAD, UNIVERSE  # noqa: E402

ETFS = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLF", "XLE", "TLT", "GLD"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--stocks", action="store_true", help="scan the whole 49-symbol universe instead of the 9 ETFs")
    ap.add_argument("--broad", action="store_true", help="also scan the 50 BROAD large caps")
    ap.add_argument("--all", action="store_true", help="ETFs + 49 hot + 50 broad (the set the ranking was tested on)")
    ap.add_argument("--held", nargs="*", default=[], help="SYMBOL:YYYY-MM-DD (entry date)")
    ap.add_argument("--entry-rsi", type=float, default=10)
    ap.add_argument("--max-hold", type=int, default=10)
    a = ap.parse_args()
    if a.all:
        a.stocks = a.broad = True
    a.symbols = a.symbols or ((UNIVERSE if a.stocks else ETFS) + (BROAD if a.broad else []))
    et = earnings.load()
    if et.empty:
        print("(no earnings table: run scripts/download_earnings.py to enable the earnings rule)")
    held = {h.split(":")[0].upper(): pd.Timestamp(h.split(":")[1]) for h in a.held}

    rows = []
    for s in sorted(set(a.symbols) | set(held)):
        try:
            d = yahoo.fetch_bars(s, "1d", "2y", regular_hours_only=False)
        except Exception as e:  # noqa: BLE001
            print(f"{s}: {e}")
            continue
        d.index = pd.to_datetime(d.index.date)
        d = closed_sessions(d)
        row = evaluate(s, d, held.get(s), et, a.entry_rsi, a.max_hold)
        rows.append(row)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.fillna("").to_string(index=False))
    buys = out[out["action"].str.startswith("BUY")]
    if len(buys):
        print(f"\nBUY candidates (most oversold first): {', '.join(buys.sort_values('rsi2')['symbol'])}")
    print("Next morning (after ~06:45 ET, Theta Terminal running): scripts/swing_pick.py ranks these by GEX + trend.")
    print("\nCheck the last date: if it is not today's session, Yahoo has not updated yet.")


if __name__ == "__main__":
    main()
