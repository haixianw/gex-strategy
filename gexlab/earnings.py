"""Earnings dates (Nasdaq earnings calendar) -> the session whose OPEN first reflects the report.

Nasdaq's public calendar API lists, per date, which companies report and when:
  time-pre-market   -> reported before the open : the gap happens at that day's open
  time-after-hours  -> reported after the close : the gap happens at the next session's open
  time-not-supplied -> unknown                  : treat both days as gap days (conservative)
download_calendar() is meant to run on the person's Mac (cloud IPs are blocked).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "earnings"
URL = "https://api.nasdaq.com/api/calendar/earnings"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/605.1.15",
           "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com",
           "Referer": "https://www.nasdaq.com/"}


def _fetch_day(day: pd.Timestamp, session) -> list[dict]:
    r = session.get(URL, params={"date": day.strftime("%Y-%m-%d")}, headers=HEADERS, timeout=60)
    r.raise_for_status()
    data = (r.json() or {}).get("data") or {}
    rows = data.get("rows") or []
    return [{"symbol": (x.get("symbol") or "").upper(), "date": day.strftime("%Y-%m-%d"),
             "time": x.get("time") or ""} for x in rows]


def download_calendar(start: str, end: str, pause: float = 0.4, verbose: bool = True) -> pd.DataFrame:
    """Fetch every weekday in [start, end]; per-day JSON cache, so re-runs only fetch new days.
    Writes data_cache/earnings/earnings.csv (symbol, date, time) and returns it."""
    import requests

    days_dir = CACHE / "days"
    days_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now().normalize()
    s = requests.Session()
    failed = []
    for i, d in enumerate(pd.bdate_range(start, end)):
        f = days_dir / f"{d:%Y-%m-%d}.json"
        if f.exists() and d < today - pd.Timedelta(days=3):  # recent / future days are refreshed
            continue
        rows = None
        for attempt in range(5):
            try:
                rows = _fetch_day(d, s)
                break
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"{d:%Y-%m-%d}: {type(e).__name__}; retry {attempt + 1}/5 ...")
                time.sleep(10 * (attempt + 1))
                s = requests.Session()
        if rows is None:  # give up on this day for now; a re-run fetches it again
            failed.append(f"{d:%Y-%m-%d}")
            continue
        f.write_text(json.dumps(rows))
        if verbose and (i % 20 == 0 or len(rows)):
            print(f"{d:%Y-%m-%d}: {len(rows)} reports")
        time.sleep(pause)
    if failed:
        print(f"\n{len(failed)} days could not be fetched (re-run the script to retry): {' '.join(failed)}")
    return build_table()


def build_table() -> pd.DataFrame:
    parts = []
    for f in sorted((CACHE / "days").glob("*.json")):
        parts.extend(json.loads(f.read_text()))
    df = pd.DataFrame(parts, columns=["symbol", "date", "time"])
    df.to_csv(CACHE / "earnings.csv", index=False)
    return df


def load(path: Path | None = None) -> pd.DataFrame:
    f = path or CACHE / "earnings.csv"
    if not Path(f).exists():
        return pd.DataFrame(columns=["symbol", "date", "time"])
    df = pd.read_csv(f, dtype=str).fillna("")
    df["date"] = pd.to_datetime(df["date"])
    return df


def gap_days(table: pd.DataFrame, symbol: str) -> set[pd.Timestamp]:
    """Sessions whose open is the first price after an earnings report for `symbol`."""
    out = set()
    for _, r in table[table["symbol"] == symbol.upper()].iterrows():
        d = pd.Timestamp(r["date"]).normalize()
        nxt = d + pd.offsets.BDay(1)
        if r["time"] == "time-pre-market":
            out.add(d)
        elif r["time"] == "time-after-hours":
            out.add(nxt)
        else:
            out.update({d, nxt})
    return out
