"""Backtest of the swing strategy (also available in the dashboard, page 回测).

Prints
 1) per trade after costs by group (ETF / hot / broad) and period (IS 2024-25, OOS 2026), all vs GEX<0
 2) $4,000 cash portfolios for each ranking x positions, return per year with the share of random-choice
    runs beaten, vs SPY buy & hold
Usage:
  python scripts/swing_study.py
  python scripts/swing_study.py --positions 3 --runs 50 --no-earnings
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings, study  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--oos", default="2026-01-01")
    ap.add_argument("--positions", nargs="*", type=int, default=[2, 3, 4])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--no-earnings", action="store_true")
    ap.add_argument("--symbols", nargs="*", default=ALL)
    ap.add_argument("--no-market-filter", action="store_true", help="also enter when SPY < SMA200")
    a = ap.parse_args()
    daily, gex = study.load_universe(a.symbols)
    et = None if a.no_earnings else earnings.load()
    if et is not None and et.empty:
        print("no earnings table (python scripts/update_data.py) -> without the earnings rule")
        et = None
    t = study.build_trades(daily, gex, a.start, et, a.oos, market_filter=not a.no_market_filter)
    print(f"{len(daily)} symbols with bars, {len(gex)} with GEX, {len(t)} trades, "
          f"earnings rule {'on' if et is not None else 'off'}, "
          f"market filter {'off' if a.no_market_filter else 'on (SPY > SMA200)'}")
    pd.set_option("display.width", 250)

    rows = []
    for (grp, per), g in t.groupby(["group", "period"]):
        rows.append({"group": grp, "period": per, "GEX": "all", **study.per_trade(g)})
        rows.append({"group": grp, "period": per, "GEX": "GEX<0", **study.per_trade(g[g["neg"]])})
    print("\n=== 1) per trade after costs ===")
    print(pd.DataFrame(rows).to_string(index=False))

    for mp in a.positions:
        rnd = pd.DataFrame([study.year_returns(eq, 4000.0) | {"total": (eq.iloc[-1] / 4000 - 1) * 100}
                            for eq in study.random_runs(t, daily, mp, a.runs)])
        rows = []
        for label in study.RANKINGS:
            tk, eq = study.run(t, daily, mp, label)
            yr = study.year_returns(eq, 4000.0) | {"total": (eq.iloc[-1] / 4000 - 1) * 100}
            row = {"choose": label}
            for k in rnd.columns:
                row[str(k)] = f"{yr[k]:+.1f} ({(rnd[k] < yr[k]).mean() * 100:.0f}%)"
            row["maxDD%"] = round(((eq / eq.cummax()) - 1).min() * 100, 1)
            row["trades"] = len(tk)
            rows.append(row)
        for q, lab in ((0.1, "random p10"), (0.5, "random median"), (0.9, "random p90")):
            rows.append({"choose": lab, **{str(k): f"{rnd[k].quantile(q):+.1f}" for k in rnd.columns}})
        print(f"\n=== 2) {mp} positions, $4,000: return % (share of {a.runs} random runs beaten) ===")
        print(pd.DataFrame(rows).fillna("").to_string(index=False))
    if "SPY" in daily:
        sp = daily["SPY"]["close"]
        sp = sp[sp.index >= pd.Timestamp(a.start)]
        eq = sp / sp.iloc[0] * 4000
        print("\nSPY buy & hold:", {y: round(float(v), 1) for y, v in study.year_returns(eq, 4000.0).items()},
              f"total {(sp.iloc[-1] / sp.iloc[0] - 1) * 100:.1f}%, maxDD {((sp / sp.cummax()) - 1).min() * 100:.1f}%")
    out = Path(__file__).resolve().parents[1] / "data_cache" / "study"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "swing_trades.csv", index=False)


if __name__ == "__main__":
    main()
