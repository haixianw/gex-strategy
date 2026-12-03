"""Baseline study: what happens after 5-minute BOS/CHOCH events, with NO GEX filter.

This is the control group. Later we split the same events by GEX regime
(negative vs positive, percentile) and check whether the filter adds an edge.

Usage: python scripts/bos_baseline.py SPY [--left 3 --right 3 --horizon 6]
(horizon in bars; 6 x 5m = 30 minutes)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import yahoo  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402


def forward_returns(bars: pd.DataFrame, horizon: int) -> pd.Series:
    """Return from this bar's close to the close `horizon` bars later, same session only."""
    fwd = bars.groupby(bars.index.date)["close"].shift(-horizon)
    return fwd / bars["close"] - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", default="SPY")
    ap.add_argument("--left", type=int, default=3)
    ap.add_argument("--right", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=6)
    a = ap.parse_args()

    bars = yahoo.fetch_bars(a.symbol, "5m", "60d")
    out = detect_structure(bars, a.left, a.right)
    out["fwd"] = forward_returns(out, a.horizon)
    ev = out[out["event"] != ""].dropna(subset=["fwd"])
    ev["dir"] = np.where(ev["event"].str.endswith("UP"), 1, -1)
    ev["signed_fwd_bp"] = ev["dir"] * ev["fwd"] * 1e4

    days = out.index.normalize().nunique()
    print(f"{a.symbol} 5m bars: {len(out)} over {days} sessions "
          f"({out.index[0].date()} .. {out.index[-1].date()}); swings left={a.left} right={a.right}")
    print(f"Forward horizon: {a.horizon} bars ({a.horizon*5} min). signed = return in the break direction\n")
    g = ev.groupby("event")["signed_fwd_bp"]
    tbl = pd.DataFrame({
        "count": g.size(),
        "mean_bp": g.mean().round(2),
        "median_bp": g.median().round(2),
        "hit_rate": g.apply(lambda x: (x > 0).mean()).round(3),
        "t_stat": g.apply(lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan).round(2),
    })
    print(tbl.to_string())
    allv = ev["signed_fwd_bp"]
    print(f"\nALL events: n={len(allv)} mean={allv.mean():.2f}bp hit={(allv>0).mean():.3f}")
    base = out["fwd"].dropna().abs() * 1e4
    print(f"Unconditional |{a.horizon*5}m move| mean: {base.mean():.1f}bp")


if __name__ == "__main__":
    main()
