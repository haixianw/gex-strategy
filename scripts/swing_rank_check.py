"""Robustness of the cross-sectional choice (GEX + trend) found in swing_study section 4.

For max positions 2/3/4 and earnings rule on (default) this prints, per YEAR:
  - each ranking (GEX+trend with GEX weight 0.33/0.5/0.67, lowest GEX, strongest trend, RSI2)
  - the random-choice distribution (p10 / median / p90 over --runs) and the share of random runs
    that the ranking beats ("beats%"). A choice that is real should beat most random runs in
    every year and at every number of positions, and not depend on the exact weight.
Usage:
  python scripts/swing_rank_check.py                    # all 99 symbols, earnings rule on
  python scripts/swing_rank_check.py --runs 50 --no-earnings
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gexlab import earnings  # noqa: E402
from gexlab.regime import trailing_percentile  # noqa: E402
from gexlab.swing import portfolio  # noqa: E402
from gexlab.universe import BROAD, UNIVERSE  # noqa: E402
from swing_study import ROOT, build_main, load_daily  # noqa: E402


def year_returns(eq: pd.Series, start_eq: float, years) -> dict:
    out = {}
    prev = start_eq
    for y in years:
        e = eq[eq.index.year == y]
        if e.empty:
            out[y] = np.nan
            continue
        out[y] = (e.iloc[-1] / prev - 1) * 100
        prev = e.iloc[-1]
    out["total"] = (eq.iloc[-1] / start_eq - 1) * 100 if len(eq) else np.nan
    dd = (eq / eq.cummax() - 1).min() * 100 if len(eq) else np.nan
    out["maxDD"] = dd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--oos", default="2026-01-01")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--no-earnings", action="store_true")
    ap.add_argument("--positions", nargs="*", type=int, default=[2, 3, 4])
    a = ap.parse_args()
    start, oos = pd.Timestamp(a.start), pd.Timestamp(a.oos)
    daily, gex = {}, {}
    for s in UNIVERSE + BROAD:
        d = load_daily(s)
        if d.empty:
            continue
        daily[s] = d
        f = ROOT / "data_cache" / "daily_gex" / f"{s}.csv"
        if f.exists():
            g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
            g["pct"] = trailing_percentile(g["net_gex"], 252)
            gex[s] = g
    et = None if a.no_earnings else earnings.load()
    if et is not None and et.empty:
        print("no earnings table -> running without the earnings rule")
        et = None
    t = build_main(daily, gex, start, oos, et)
    print(f"{len(daily)} symbols, {len(t)} signals, earnings rule {'on' if et is not None else 'off'}")
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    years = sorted(set(t["entry_date"].dt.year))

    by = t.groupby("entry_date")
    r_gex = by["pct"].rank(pct=True).fillna(1.0)
    r_trend = by["trend_pct"].rank(pct=True, ascending=False)
    t["gex_trend_33"] = r_gex / 3 + r_trend * 2 / 3
    t["gex_trend_50"] = (r_gex + r_trend) / 2
    t["gex_trend_67"] = r_gex * 2 / 3 + r_trend / 3
    t["gex_only"] = r_gex
    t["trend_only"] = r_trend
    ranks = [("gex_trend_50", "GEX+trend (1:1)"), ("gex_trend_33", "GEX+trend (1:2)"),
             ("gex_trend_67", "GEX+trend (2:1)"), ("gex_only", "lowest GEX"),
             ("trend_only", "strongest trend"), ("rsi2", "most oversold")]
    rng = np.random.default_rng(1)
    pd.set_option("display.width", 250)
    for mp in a.positions:
        rnd = []
        for _ in range(a.runs):
            t["rnd"] = rng.random(len(t))
            _, eq = portfolio(t, 4000.0, mp, closes=closes, rank="rnd")
            rnd.append(year_returns(eq, 4000.0, years))
        rnd = pd.DataFrame(rnd)
        rows = []
        for col, label in ranks:
            tk, eq = portfolio(t, 4000.0, mp, closes=closes, rank=col)
            yr = year_returns(eq, 4000.0, years)
            row = {"choose": label}
            for k in years + ["total"]:
                row[str(k)] = f"{yr[k]:+.1f} ({(rnd[k] < yr[k]).mean() * 100:.0f}%)"
            row["maxDD"] = round(yr["maxDD"], 1)
            row["trades"] = len(tk)
            rows.append(row)
        q = rnd.quantile([0.1, 0.5, 0.9])
        for qq, lab in ((0.1, "random p10"), (0.5, "random median"), (0.9, "random p90")):
            rows.append({"choose": lab, **{str(k): f"{q.at[qq, k]:+.1f}" for k in years + ["total"]},
                         "maxDD": round(q.at[qq, "maxDD"], 1)})
        print(f"\n=== {mp} positions, $4,000: return % per year (share of {a.runs} random runs beaten) ===")
        print(pd.DataFrame(rows).to_string(index=False))
    sp = closes["SPY"][closes.index >= start].dropna() if "SPY" in closes else None
    if sp is not None:
        print("\nSPY buy & hold:", {y: float(round((sp[sp.index.year == y].iloc[-1] / (sp[sp.index.year < y].iloc[-1] if (sp.index.year < y).any() else sp.iloc[0]) - 1) * 100, 1)) for y in years})


if __name__ == "__main__":
    main()
