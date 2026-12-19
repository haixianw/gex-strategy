"""Rule improvements tested over ~10 years (3 slots, trend ranking, market filter, earnings rule if
the table exists). Each variant is also run with RANDOM same-day choice (same seeds as the baseline)
to see whether the change helps on most paths, not just on one lucky path.

  T-bills : idle settled cash earns the 13-week T-bill yield (^IRX) minus 0.10%/yr (~ BIL / SGOV)
  stop X% : sell at the next open after a close more than X% below the entry
  vol size: position = normal size x clip(median ATR% / own ATR%, 0.5, 1)  (volatile stocks get less)
  hold N  : time exit after N days instead of 10

    python scripts/improve_study.py               # from 2018
    python scripts/improve_study.py --no-earnings
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gexlab import earnings, study  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.swing import portfolio  # noqa: E402
from gexlab.universe import ALL  # noqa: E402


def tbill_returns() -> pd.Series:
    d = yahoo.fetch_bars("^IRX", "1d", "10y", regular_hours_only=False)
    y = d["close"]
    y.index = pd.to_datetime(y.index.date)
    y = y[~y.index.duplicated(keep="last")]
    return ((y - 0.10).clip(lower=0) / 100 / 252).rename("tbill")


def summ(eq: pd.Series, tk: pd.DataFrame) -> dict:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    out = {"total%": round((eq.iloc[-1] / 4000 - 1) * 100, 1),
           "per_year%": round(((eq.iloc[-1] / 4000) ** (1 / yrs) - 1) * 100, 1),
           "maxDD%": round(((eq / eq.cummax()) - 1).min() * 100, 1),
           "worst$": round(tk["pnl"].min(), 0) if len(tk) else np.nan, "trades": len(tk)}
    for y, v in study.year_returns(eq, 4000.0).items():
        out[str(y)] = round(v, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--no-earnings", action="store_true")
    a = ap.parse_args()
    daily, gex = study.load_universe(ALL)
    et = None if a.no_earnings else earnings.load()
    et = None if et is None or et.empty else et
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    tb = tbill_returns()
    print(f"{len(daily)} symbols, earnings rule {'on' if et is not None else 'off'}, market filter on, "
          f"trend ranking, {a.slots} slots, from {a.start}")

    trades = {}

    def get_trades(stop=None, hold=10):
        k = (stop, hold)
        if k not in trades:
            trades[k] = study.build_trades(daily, gex, a.start, et, "2026-01-01", max_hold=hold,
                                           market_filter=True, stop_close_pct=stop)
        return trades[k]

    def vol_mult(t):
        med = t["atr_pct"].median()
        return (med / t["atr_pct"]).clip(0.5, 1.0)

    variants = {
        "now (baseline)": dict(),
        "T-bills": dict(tb=True),
        "stop 10%": dict(stop=0.10),
        "stop 15%": dict(stop=0.15),
        "stop 20%": dict(stop=0.20),
        "vol size": dict(vol=True),
        "hold 7": dict(hold=7),
        "T-bills + vol size": dict(tb=True, vol=True),
        "T-bills + stop 15%": dict(tb=True, stop=0.15),
    }
    rows, rnd_rows, base_rnd = [], [], None
    for name, v in variants.items():
        t = get_trades(v.get("stop"), v.get("hold", 10))
        kw = dict(closes=closes, cash_ret=tb if v.get("tb") else None,
                  size_mult=vol_mult(t) if v.get("vol") else None)
        tk, eq = portfolio(t, 4000.0, a.slots, rank="s_trend", **kw)
        rows.append({"variant": name, **summ(eq, tk)})
        rng = np.random.default_rng(1)
        tots, dds = [], []
        for _ in range(a.runs):
            tr = t.assign(rnd=rng.random(len(t)))
            _, e = portfolio(tr, 4000.0, a.slots, rank="rnd", **{**kw, "size_mult": vol_mult(tr) if v.get("vol") else None})
            tots.append((e.iloc[-1] / 4000 - 1) * 100)
            dds.append(((e / e.cummax()) - 1).min() * 100)
        tots, dds = np.array(tots), np.array(dds)
        if base_rnd is None:
            base_rnd = (tots, dds)
        rnd_rows.append({"variant": name, "random median total%": round(np.median(tots), 1),
                         "random median maxDD%": round(np.median(dds), 1),
                         "higher total than baseline %": round((tots > base_rnd[0]).mean() * 100) if name != "now (baseline)" else "",
                         "smaller DD than baseline %": round((dds > base_rnd[1]).mean() * 100) if name != "now (baseline)" else ""})
        print(f"  done: {name}", flush=True)
    pd.set_option("display.width", 300)
    print("\n=== 1) trend-ranked portfolio ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n=== 2) same variants with RANDOM same-day choice, {a.runs} runs (same seeds) ===")
    print(pd.DataFrame(rnd_rows).to_string(index=False))


if __name__ == "__main__":
    main()
