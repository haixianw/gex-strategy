"""How full was the 3-slot portfolio in the backtest? (days with 0/1/2/3 positions, cash invested,
how often the rule had no signal at all).
    python scripts/slot_usage.py            # GEX+trend ranking, 3 slots, earnings rule, from 2024
    python scripts/slot_usage.py --slots 2 4
Also compares the leftover-cash top-up (extra shares of today's new positions, each capped at
(1 + topup) x its normal size) against the current sizing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from gexlab import earnings, study  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--slots", nargs="*", type=int, default=[3])
    ap.add_argument("--topups", nargs="*", type=float, default=[0.0, 0.25, 0.5, 1.0])
    ap.add_argument("--runs", type=int, default=30, help="random-choice runs per top-up level (same seeds)")
    ap.add_argument("--no-market-filter", action="store_true", help="also enter when SPY < SMA200")
    a = ap.parse_args()
    daily, gex = study.load_universe(ALL)
    et = earnings.load()
    et = None if et.empty else et
    t = study.build_trades(daily, gex, a.start, et, "2026-01-01", market_filter=not a.no_market_filter)
    ref = daily["SPY"] if "SPY" in daily else next(iter(daily.values()))
    sessions = ref.index[ref.index >= pd.Timestamp(a.start)]
    pd.set_option("display.width", 250)
    print(f"{len(daily)} symbols, {len(t)} rule trades, earnings rule {'on' if et is not None else 'off'}, "
          f"market filter {'off' if a.no_market_filter else 'on (SPY > SMA200)'}")
    for k in a.slots:
        tk, eq = study.run(t, daily, k)
        print(f"\n=== {k} slots, ranking {study.DEFAULT_RANKING} ===")
        print(study.utilization(tk, t, sessions, eq, k).to_string(index=False))
        rows = []
        for tu in a.topups:
            tk, eq = study.run(t, daily, k, topup=tu)
            u = study.utilization(tk, t, sessions, eq, k).set_index("year").loc["all"]
            st = study.stats(tk, eq)
            size = (tk["shares"] * tk["entry"]) if len(tk) else pd.Series(dtype=float)
            rows.append({"top-up": "none (now)" if tu == 0 else f"up to +{tu:.0%}",
                         "invested %": u["invested % of equity"], "avg position $": round(size.mean(), 0),
                         "biggest position $": round(size.max(), 0),
                         **{c: st.get(c) for c in ("trades", "total%", "maxDD%", "sharpe", "2024%", "2025%", "2026%",
                                                   "worst$", "costs$")}})
        print(f"\n=== {k} slots: leftover-cash top-up ===")
        print(pd.DataFrame(rows).to_string(index=False))
        if a.runs:
            base, rr = None, []
            for tu in a.topups:  # same random picks for every level -> isolates the sizing effect
                tot = pd.Series([(e.iloc[-1] / 4000 - 1) * 100 for e in study.random_runs(t, daily, k, a.runs, topup=tu)])
                dd = pd.Series([((e / e.cummax()) - 1).min() * 100 for e in study.random_runs(t, daily, k, a.runs, topup=tu)])
                base = tot if base is None else base
                rr.append({"top-up": "none (now)" if tu == 0 else f"up to +{tu:.0%}", "p10 total%": round(tot.quantile(.1), 1),
                           "median total%": round(tot.median(), 1), "p90 total%": round(tot.quantile(.9), 1),
                           "median maxDD%": round(dd.median(), 1),
                           "beats none in same run %": round((tot > base).mean() * 100, 0) if tu else ""})
            print(f"\n=== {k} slots: top-up with RANDOM same-day choice, {a.runs} runs (is the gain robust?) ===")
            print(pd.DataFrame(rr).to_string(index=False))


if __name__ == "__main__":
    main()
