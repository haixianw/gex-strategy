"""Where everything lives on disk (data_cache/ is git-ignored) and how to load it.

data_cache/daily/<SYM>.csv        daily OHLCV, regular session (Yahoo), updated by update_daily()
data_cache/daily_gex/<SYM>.csv    open Net GEX per day (ThetaData), see scripts/update_data.py
data_cache/earnings/earnings.csv  earnings dates (Nasdaq calendar)
data_cache/live/                  positions.csv, closed.csv, swing_picks.csv (your journal)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .regime import trailing_percentile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache"
DAILY = CACHE / "daily"
GEX = CACHE / "daily_gex"
LIVE = CACHE / "live"


def update_daily(symbols, range_: str = "10y", verbose: bool = True) -> list[str]:
    """Download daily bars from Yahoo for each symbol (overwrites). Returns failed symbols."""
    from .data import yahoo

    DAILY.mkdir(parents=True, exist_ok=True)
    failed = []
    for s in symbols:
        try:
            d = yahoo.fetch_bars(s, "1d", range_, regular_hours_only=False)
            d.index = pd.to_datetime(d.index.date)
            d.index.name = "date"
            d = d[~d.index.duplicated(keep="last")]
            d.to_csv(DAILY / f"{s}.csv")
            if verbose:
                print(f"{s}: {len(d)} days, last {d.index[-1]:%Y-%m-%d}")
        except Exception as e:  # noqa: BLE001
            failed.append(s)
            if verbose:
                print(f"{s}: {e}")
    return failed


def update_gex(symbols, start: str = "2023-01-01", end: str | None = None, workers: int = 4,
               verbose: bool = True) -> None:
    """Append missing days of open GEX (ThetaData, Theta Terminal running) to daily_gex/<SYM>.csv.
    A symbol without a file is built from `start` (takes a while)."""
    from .data import thetadata as td

    end = end or pd.Timestamp.now(tz="America/New_York").strftime("%Y%m%d")
    GEX.mkdir(parents=True, exist_ok=True)
    for s in symbols:
        f = GEX / f"{s}.csv"
        old = pd.read_csv(f, index_col="date", parse_dates=True).sort_index() if f.exists() else pd.DataFrame()
        first = (old.index.max() + pd.Timedelta(days=1)) if len(old) else pd.Timestamp(start)
        if first > pd.Timestamp(end):
            continue
        a = first.strftime("%Y%m%d")
        if verbose:
            print(f"== {s}: GEX {a} .. {end}")
        td.prefetch_daily(s, a, end, workers=workers, verbose=verbose and not len(old))
        new = td.daily_gex_history(s, a, end, verbose=False)
        if len(new):
            new.index = pd.to_datetime(new.index)
            out = pd.concat([x.dropna(axis=1, how="all") for x in (old, new) if len(x)])
            out = out[~out.index.duplicated(keep="last")].sort_index()
            out.index.name = "date"
            out.to_csv(f)
            if verbose:
                print(f"   +{len(new)} days, last {out.index.max():%Y-%m-%d}")


def backfill_gex(symbols, start: str = "2017-01-01", workers: int = 4, verbose: bool = True) -> None:
    """Extend daily_gex/<SYM>.csv BACKWARDS to `start` (ThetaData; Theta Terminal running).
    Resumable: each finished symbol is saved; downloaded days stay in the ThetaData cache."""
    from .data import thetadata as td

    GEX.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(symbols, 1):
        f = GEX / f"{s}.csv"
        old = pd.read_csv(f, index_col="date", parse_dates=True).sort_index() if f.exists() else pd.DataFrame()
        first_old = old.index.min() if len(old) else pd.Timestamp.now().normalize()
        a = pd.Timestamp(start)
        b = first_old - pd.Timedelta(days=1)
        if a > b - pd.Timedelta(days=5):
            continue
        if verbose:
            print(f"== [{i}/{len(symbols)}] {s}: GEX {a:%Y-%m-%d} .. {b:%Y-%m-%d}", flush=True)
        td.prefetch_daily(s, a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), workers=workers, verbose=False)
        new = td.daily_gex_history(s, a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), verbose=False)
        if len(new):
            new.index = pd.to_datetime(new.index)
            out = pd.concat([new, old]) if len(old) else new
            out = out[~out.index.duplicated(keep="last")].sort_index()
            out.index.name = "date"
            out.to_csv(f)
        if verbose:
            print(f"   +{len(new)} days (first {new.index.min():%Y-%m-%d})" if len(new) else
                  "   no data (not listed yet / no options then)", flush=True)


def load_daily(symbol: str) -> pd.DataFrame:
    f = DAILY / f"{symbol}.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
    return d.dropna(subset=["open", "high", "low", "close"])


def load_gex(symbol: str, window: int = 252) -> pd.DataFrame:
    """Daily open GEX with 'pct' = percentile vs own trailing `window` days (no look-ahead)."""
    f = GEX / f"{symbol}.csv"
    if not f.exists():
        return pd.DataFrame()
    g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
    g = g[~g.index.duplicated(keep="last")]
    g["pct"] = trailing_percentile(g["net_gex"], window)
    return g


def freshness(symbols) -> pd.DataFrame:
    """Last date of each data set per symbol (for the data page)."""
    rows = []
    for s in symbols:
        d = DAILY / f"{s}.csv"
        g = GEX / f"{s}.csv"
        last_bar = pd.read_csv(d, usecols=["date"])["date"].max() if d.exists() else ""
        last_gex = pd.read_csv(g, usecols=["date"])["date"].max() if g.exists() else ""
        rows.append({"symbol": s, "last_bar": str(last_bar)[:10], "last_gex": str(last_gex)[:10]})
    return pd.DataFrame(rows)
