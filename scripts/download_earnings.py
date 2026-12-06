"""Download historical + upcoming earnings dates (Nasdaq calendar, free, no key) for ALL US stocks.

Usage: python scripts/download_earnings.py [START] [END]
Default START 2023-01-01, END = 45 days from today. ~0.5 s per weekday (~10 min first time);
cached per day, re-runs only refresh the last few days and the future.
Writes data_cache/earnings/earnings.csv (symbol, date, time).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings  # noqa: E402
from gexlab.universe import BROAD, UNIVERSE  # noqa: E402


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else "2023-01-01"
    end = sys.argv[2] if len(sys.argv) > 2 else (pd.Timestamp.now() + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    df = earnings.download_calendar(start, end)
    ours = df[df["symbol"].isin(UNIVERSE + BROAD)]
    print(f"\n{len(df)} reports in total, {len(ours)} for our {len(set(UNIVERSE + BROAD))} symbols "
          f"-> {earnings.CACHE / 'earnings.csv'}")
    cnt = ours.groupby("symbol").size()
    missing = sorted(set(UNIVERSE + BROAD) - set(cnt.index))
    print("reports per symbol (min/median):", int(cnt.min()) if len(cnt) else 0, int(cnt.median()) if len(cnt) else 0)
    print("symbols with no reports (ETFs are expected here):", " ".join(missing))


if __name__ == "__main__":
    main()
