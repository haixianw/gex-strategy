"""Robustness grid for the FVG rules: every parameter combo on SPY/QQQ x first/second half.

We pick parameters by their WORST case across the 4 cells (2 symbols x 2 halves),
not by the single best backtest, to reduce overfitting on a short sample.
Usage: python scripts/fvg_grid.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.backtest import BacktestConfig, run, stats  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.fvg import after_bos_filter, fvg_signals  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402

GRID = {
    "context": ["none", "trend", "bos<=6", "bos<=12"],
    "target_r": [1.0, 1.5, 2.0, 3.0, None],
    "breakeven": [None, 1.0],
    "entry": ["top", "mid"],
    "min_gap_atr": [0.0, 0.15],
}


def main():
    data = {s: detect_structure(yahoo.fetch_bars(s, "5m", "60d"), 3, 3) for s in ("SPY", "QQQ")}
    cells = {}
    for s, b in data.items():
        days = sorted(set(b.index.date))
        mid = days[len(days) // 2]
        cells[(s, "H1")] = b[b.index.date < mid]
        cells[(s, "H2")] = b[b.index.date >= mid]
    rows = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(GRID, combo))
        for (sym, half), b in cells.items():
            sig = fvg_signals(b, entry=p["entry"], min_gap_atr=p["min_gap_atr"], stop_buffer_atr=0.1)
            if p["context"] == "none":
                allow = None
            elif p["context"] == "trend":
                allow = after_bos_filter(b, within=None)
            else:
                allow = after_bos_filter(b, within=int(p["context"].split("<=")[1]))
            cfg = BacktestConfig(target_r=p["target_r"], breakeven_at_r=p["breakeven"],
                                 first_entry_time="09:45")
            tr, eq = run(b, cfg, allow=allow, signals=sig)
            st = stats(tr, eq, cfg.equity)
            rows.append({**p, "cell": f"{sym}-{half}", "trades": st.get("trades", 0),
                         "pf": st.get("profit_factor", np.nan), "ret": st.get("total_return_%", 0.0),
                         "avg_R": st.get("avg_R", np.nan)})
    df = pd.DataFrame(rows)
    df["target_r"] = df["target_r"].fillna("EOD")
    df["breakeven"] = df["breakeven"].fillna("no")
    keys = list(GRID)
    agg = df.groupby(keys).agg(min_trades=("trades", "min"), worst_pf=("pf", "min"),
                               mean_pf=("pf", "mean"), mean_ret=("ret", "mean"),
                               worst_ret=("ret", "min")).reset_index()
    agg = agg[agg.min_trades >= 8].sort_values("worst_pf", ascending=False)
    print("Top 15 by worst-case profit factor across SPY/QQQ x two halves:")
    print(agg.head(15).round(2).to_string(index=False))
    print("\nAverage profit factor by each parameter value (marginal effect):")
    for k in keys:
        print(f"  {k}: " + ", ".join(f"{v}={g:.2f}" for v, g in df.groupby(k)["pf"].mean().items()))
    out = Path(__file__).resolve().parents[1] / "data_cache"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "fvg_grid_cells.csv", index=False)


if __name__ == "__main__":
    main()
