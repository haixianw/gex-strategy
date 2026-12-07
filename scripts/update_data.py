"""Update all data the strategy needs.

  python scripts/update_data.py              # daily bars (Yahoo) + earnings (Nasdaq) + GEX (ThetaData)
  python scripts/update_data.py --no-gex     # without Theta Terminal
  python scripts/update_data.py --only bars
GEX: appends the missing days per symbol; a new symbol is built from 2023-01-01 (slow, resumable).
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
    a = ap.parse_args()
    do = {a.only} if a.only else {"bars", "earnings"} | (set() if a.no_gex else {"gex"})
    if "bars" in do:
        print("== daily bars (Yahoo)")
        failed = store.update_daily(a.symbols, verbose=False)
        print(f"   {len(a.symbols) - len(failed)} ok" + (f", failed: {' '.join(failed)}" if failed else ""))
    if "earnings" in do:
        print("== earnings dates (Nasdaq)")
        end = (pd.Timestamp.now() + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        df = earnings.download_calendar("2023-01-01", end, verbose=False)
        print(f"   {len(df)} reports in table")
    if "gex" in do:
        print("== open GEX (ThetaData; Theta Terminal must be running)")
        store.update_gex(a.symbols)
    print(store.freshness(a.symbols).groupby(["last_bar", "last_gex"]).size().rename("symbols").to_string())


if __name__ == "__main__":
    main()
