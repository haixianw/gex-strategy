"""Can strategy v1 beat its costs? Gross vs cost vs net R by stop width and bar size.

Finding from gex_filter_study (2026-12-04): v1's gross edge is ~0 R (none) to +0.05 R
(neg_low20 days), but costs are ~0.10-0.12 R per trade because stops are tight.
Cost in R falls as the stop gets wider, so this study checks:
  bar size  : 5m vs 15m (15m = same rules on 15-minute bars -> wider gaps and stops)
  min stop  : only trades whose stop distance >= 5 / 15 / 30 bps of price
  filter    : none vs neg_low20 (net GEX < 0 and lowest 20% of trailing 252 days)
  period    : in-sample 2024-2025 vs out-of-sample 2026 (choose on IS, check on OOS)
Each symbol is run once per bar size (margin-like, long+short); min-stop and GEX
filters are applied to the resulting trades afterwards (approximation: a skipped trade
would have freed the position for a later one).

Usage:
  python scripts/cost_lever_study.py --gex-dir data_cache/daily_gex --start 20240101
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.backtest import run  # noqa: E402
from gexlab.regime import trailing_percentile  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample(bars: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = bars.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open"])
    return out.between_time("09:30", "15:55")


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    net = t["netR"]
    return {"n": len(t), "win%": round((net > 0).mean() * 100, 1), "grossR": round(t["grossR"].mean(), 3),
            "costR": round(t["costR"].mean(), 3), "netR": round(net.mean(), 3),
            "t_net": round(net.mean() / net.std() * np.sqrt(len(net)), 2) if len(net) > 1 else np.nan,
            "short_netR": round(net[t["dir"] == -1].mean(), 3) if (t["dir"] == -1).any() else np.nan,
            "long_netR": round(net[t["dir"] == 1].mean(), 3) if (t["dir"] == 1).any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--oos", default="20260101", help="out-of-sample start")
    ap.add_argument("--out", default="data_cache/study")
    a = ap.parse_args()
    from gexlab.data import ibkr

    start = pd.Timestamp(a.start).strftime("%Y-%m-%d")
    parts = []
    for s in a.symbols:
        f = Path(a.gex_dir) / f"{s}.csv"
        raw = ibkr.load_bars(s, start)
        if raw.empty or not f.exists():
            print(f"skip {s}")
            continue
        g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
        pct = trailing_percentile(g["net_gex"], 252)
        good = ((pct <= 0.2) & (g["net_gex"] < 0)).fillna(False)
        good_days = set(good[good].index.date)
        for bar, rule, flat in [("5m", None, "15:55"), ("15m", "15min", "15:45")]:
            b = raw if rule is None else resample(raw, rule)
            b = detect_structure(b, 3, 3)
            sg, al = v1.signals(b)
            tr, _ = run(b, v1.config(flat_time=flat), allow=al, signals=sg)
            if tr.empty:
                continue
            risk = (tr["entry"] - tr["stop"]).abs() * tr["shares"]
            tr = tr.assign(symbol=s, bar=bar, grossR=tr["gross"] / risk, costR=tr["costs"] / risk,
                           netR=tr["pnl"] / risk,
                           stop_bps=(tr["entry"] - tr["stop"]).abs() / tr["entry"] * 1e4)
            d = pd.to_datetime(tr["entry_time"], utc=True).dt.tz_convert("America/New_York")
            tr["gex_ok"] = [x in good_days for x in d.dt.date]
            tr["period"] = np.where(d >= pd.Timestamp(a.oos).tz_localize("America/New_York"), "OOS", "IS")
            parts.append(tr)
        print(f"done {s}")

    t = pd.concat(parts, ignore_index=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "trades_cost_lever.csv", index=False)
    rows = []
    for bar in ["5m", "15m"]:
        for flt in ["none", "neg_low20"]:
            for mr in [5, 15, 30]:
                for per in ["IS", "OOS"]:
                    m = (t["bar"] == bar) & (t["stop_bps"] >= mr) & (t["period"] == per)
                    if flt == "neg_low20":
                        m &= t["gex_ok"]
                    rows.append({"bar": bar, "filter": flt, "min_stop_bps": mr, "period": per, **summary(t[m])})
    pd.set_option("display.width", 250)
    print("\nR per trade (gross = before costs, net = after). t_net > 2 would be meaningful.")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nmedian stop distance (bps):", t.groupby("bar")["stop_bps"].median().round(1).to_dict())


if __name__ == "__main__":
    main()
