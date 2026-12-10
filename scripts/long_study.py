"""The swing rule over ~10 years (2016-now). By default WITHOUT GEX and without the earnings rule;
--gex / --earnings use them once their history has been filled (update_data.py --from 2017-01-01).
"trend first" = rank by trend, or by GEX + trend with --gex. Answers: how does the rule behave in
2018 Q4, the 2020 crash and the 2022 bear market?
    python scripts/long_study.py --download     # first time: 10 years of Yahoo daily bars (overwrites, ~2 min)
    python scripts/long_study.py
Caveat: the 99 symbols are today's list -> survivorship bias grows the further back you go.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gexlab import earnings, store, study  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--market-filter", action="store_true", help="enter only when SPY > its SMA200")
    ap.add_argument("--earnings", action="store_true", help="use the earnings rule (needs history: update_data --from)")
    ap.add_argument("--gex", action="store_true", help="rank by GEX + trend (needs GEX history: update_data --from)")
    a = ap.parse_args()
    if a.download:
        bad = store.update_daily(ALL, range_="10y", verbose=False)
        print("download failed:", bad or "none")
    daily, gex = study.load_universe(ALL)
    et = earnings.load() if a.earnings else None
    if et is not None:
        print(f"earnings table from {pd.to_datetime(et['date']).min():%Y-%m-%d}")
    if a.gex:
        print(f"GEX history from {min(g.index.min() for g in gex.values()):%Y-%m-%d} "
              f"(percentile needs ~1 year before it is used)")
    else:
        gex = {}
    first = {s: d.index[0] for s, d in daily.items()}
    t = study.build_trades(daily, gex, a.start, et, "2026-01-01", market_filter=a.market_filter)
    t["year"] = t["entry_date"].dt.year
    pd.set_option("display.width", 250)
    t0 = min(first.values())
    late = sorted(s for s, f in first.items() if f > t0 + pd.Timedelta(days=30))
    print(f"{len(daily)} symbols, {len(t)} rule trades from {a.start}; "
          f"market filter {'on' if a.market_filter else 'off'}; bars from {t0:%Y-%m-%d}; "
          f"{len(late)} symbols listed later: {' '.join(late)}")

    rows = []
    for y, g in t.groupby("year"):
        rows.append({"year": y, **study.per_trade(g)})
    print("\n=== 1) per trade after costs, by year (all signals, no ranking) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    k = a.slots
    res = {}
    main_col = "s_gex_trend" if a.gex else "s_trend"
    for lab, col in (("trend first", main_col), ("most oversold first", "rsi2")):
        tk, eq = study.run(t, daily, k, col)
        res[lab] = eq
    rnd = study.random_runs(t, daily, k, a.runs)
    spy = daily["SPY"]["close"]
    spy = spy[spy.index >= pd.Timestamp(a.start)]
    spy_eq = spy / spy.iloc[0] * 4000

    def yearly(eq):
        return pd.Series(study.year_returns(eq, 4000.0))

    def yearly_dd(eq):
        return pd.Series({y: ((e / e.cummax()) - 1).min() * 100 for y, e in eq.groupby(eq.index.year)})

    tab = pd.DataFrame({lab: yearly(eq).round(1) for lab, eq in res.items()})
    ry = pd.DataFrame([yearly(e) for e in rnd])
    tab["random median"] = ry.median().round(1)
    tab["random p10"] = ry.quantile(.1).round(1)
    tab["random p90"] = ry.quantile(.9).round(1)
    tab["SPY"] = yearly(spy_eq).round(1)
    tab["maxDD trend-first"] = yearly_dd(res["trend first"]).round(1)
    tab["maxDD SPY"] = yearly_dd(spy_eq).round(1)
    print(f"\n=== 2) {k} slots, $4,000 cash account: return % per year ===")
    print(tab.to_string())

    def summ(eq):
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        return {"total%": round((eq.iloc[-1] / 4000 - 1) * 100, 1),
                "per_year%": round(((eq.iloc[-1] / 4000) ** (1 / yrs) - 1) * 100, 1),
                "maxDD%": round(((eq / eq.cummax()) - 1).min() * 100, 1)}
    s = {lab: summ(eq) for lab, eq in res.items()}
    rs = pd.DataFrame([summ(e) for e in rnd])
    s["random median"] = rs.median().round(1).to_dict()
    s["SPY buy & hold"] = summ(spy_eq)
    print("\n=== 3) whole period ===")
    print(pd.DataFrame(s).T.to_string())
    crises = {"2018 Q4": ("2018-10-01", "2018-12-31"), "2020 crash": ("2020-02-19", "2020-03-23"),
              "2022 bear": ("2022-01-03", "2022-10-12"), "2025 Apr tariff": ("2025-02-19", "2025-04-08")}
    rows = []
    for name, (a0, a1) in crises.items():
        r = {"period": name}
        for lab, eq in list(res.items()) + [("SPY", spy_eq)]:
            e = eq[(eq.index >= a0) & (eq.index <= a1)]
            r[lab] = round((e.iloc[-1] / e.iloc[0] - 1) * 100, 1) if len(e) > 1 else np.nan
        rr = [(e[(e.index >= a0) & (e.index <= a1)]) for e in rnd]
        r["random median"] = round(np.median([(x.iloc[-1] / x.iloc[0] - 1) * 100 for x in rr if len(x) > 1]), 1)
        rows.append(r)
    print("\n=== 4) crisis windows: return % ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
