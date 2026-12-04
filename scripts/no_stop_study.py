"""No stop loss, take-profit only (the person's request 2026-12-04) vs the original v1 exits.

Same entries as strategy v1 (FVG after BOS), $4,000 cash account, one position at a time,
index shorts via SH/PSQ/RWM. Without a stop each trade uses all settled cash and exits only
at the target or at 15:55 (no overnight holds). The target is k x the distance to the
v1 stop level (which is no longer an order, just a ruler for the target).

Usage:
  python scripts/no_stop_study.py --start 2024-01-01
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.portfolio import run_portfolio  # noqa: E402
from gexlab.regime import to_bar_allow, trailing_percentile  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ETFS = {"SPY", "QQQ", "IWM"}
NY = "America/New_York"


def report(tr: pd.DataFrame, eq: pd.Series, start_eq: float = 4000.0) -> dict:
    if tr.empty:
        return {"trades": 0}
    pnl = tr["pnl"]
    notional = tr["shares"] * tr["entry"]
    pct = pnl / notional * 100
    daily = eq.groupby(eq.index.date).last()
    dd = (eq / eq.cummax() - 1).min() * 100
    return {
        "trades": len(tr), "win%": round((pnl > 0).mean() * 100, 1),
        "avg_win$": round(pnl[pnl > 0].mean(), 2), "avg_loss$": round(pnl[pnl <= 0].mean(), 2),
        "worst$": round(pnl.min(), 2), "worst_%pos": round(pct.min(), 2),
        "target%": round((tr["reason"] == "target").mean() * 100, 1),
        "costs$": round(tr["costs"].sum(), 0),
        "gross_ret%": round((pnl + tr["costs"]).sum() / start_eq * 100, 1),
        "net_ret%": round((daily.iloc[-1] / start_eq - 1) * 100, 1),
        "maxDD%": round(dd, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--oos", default="2026-01-01")
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    a = ap.parse_args()
    from gexlab.data import ibkr

    bars, sigs, allow_all, allow_gex = {}, {}, {}, {}
    for s in UNIVERSE:
        raw = ibkr.load_bars(s, a.start)
        f = Path(a.gex_dir) / f"{s}.csv"
        if raw.empty or not f.exists():
            continue
        b = detect_structure(raw, 3, 3)
        sg, al = v1.signals(b)
        al = al.assign(short=al["short"] & (s in ETFS))
        g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
        ok = ((trailing_percentile(g["net_gex"], 252) <= 0.2) & (g["net_gex"] < 0)).fillna(False)
        bars[s], sigs[s], allow_all[s], allow_gex[s] = b, sg, al, al & to_bar_allow(b.index, ok)
        print(f"loaded {s}")

    variants = [("v1: stop + 3R", dict(use_stop=True, target_r=3.0))]
    variants += [(f"no stop, target {k}R", dict(use_stop=False, target_r=k)) for k in (0.5, 1.0, 2.0, 3.0)]
    variants += [("no stop, no target (hold to 15:55)", dict(use_stop=False, target_r=None))]
    oos = pd.Timestamp(a.oos).tz_localize(NY)
    rows = []
    for fname, allow in (("none", allow_all), ("neg_low20", allow_gex)):
        for name, kw in variants:
            cfg = v1.config(cash_account=True, short_via_inverse_etf=True, **kw)
            tr, eq = run_portfolio(bars, sigs, allow, cfg)
            et = pd.to_datetime(tr["entry_time"], utc=True).dt.tz_convert(NY) if len(tr) else pd.Series(dtype=object)
            for per, m in (("all", et == et), ("IS", et < oos), ("OOS", et >= oos)):
                t = tr[m.to_numpy()] if len(tr) else tr
                e = eq[eq.index < oos] if per == "IS" else eq[eq.index >= oos] if per == "OOS" else eq
                start_eq = float(e.iloc[0]) if per == "OOS" and len(e) else 4000.0
                rows.append({"filter": fname, "variant": name, "period": per, **report(t, e, start_eq)})
            print(f"done {fname} / {name}")
    pd.set_option("display.width", 250)
    print("\n$4,000 cash account, one position at a time (worst_%pos = worst single trade as % of position)")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
