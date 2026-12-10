"""Update all data the strategy needs.

  python scripts/update_data.py              # daily bars (Yahoo) + earnings (Nasdaq) + GEX (ThetaData)
  python scripts/update_data.py --no-gex     # without Theta Terminal
  python scripts/update_data.py --only bars
GEX: appends the missing days per symbol; a new symbol is built from 2023-01-01 (slow, resumable).

History back to 2017 (for the long backtest; GEX takes many hours, can be stopped and restarted):
  python scripts/update_data.py --only earnings --from 2016-06-01
  python scripts/update_data.py --only gex --from 2017-01-01
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings, store  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bars", "earnings", "gex"])
    ap.add_argument("--no-gex", action="store_true")
    ap.add_argument("--symbols", nargs="*", default=ALL)
    ap.add_argument("--from", dest="since", help="also fill history back to this date (earnings, GEX)")
    a = ap.parse_args()
    do = {a.only} if a.only else {"bars", "earnings"} | (set() if a.no_gex else {"gex"})
    if "bars" in do:
        print("== daily bars (Yahoo)")
        failed = store.update_daily(a.symbols, verbose=False)
        print(f"   {len(a.symbols) - len(failed)} ok" + (f", failed: {' '.join(failed)}" if failed else ""))
    if "earnings" in do:
        print("== earnings dates (Nasdaq)")
        end = (pd.Timestamp.now() + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        df = earnings.download_calendar(a.since or "2023-01-01", end, verbose=False)
        print(f"   {len(df)} reports in table")
    if "gex" in do:
        print("== open GEX (ThetaData; Theta Terminal must be running)")
        if a.since:
            store.backfill_gex(a.symbols, a.since)
        store.update_gex(a.symbols)
    print(store.freshness(a.symbols).groupby(["last_bar", "last_gex"]).size().rename("symbols").to_string())


if __name__ == "__main__":
    main()
