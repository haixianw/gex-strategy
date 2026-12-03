"""Run the structure-break backtest on recent Yahoo 5m bars (no GEX filter yet).

Usage: python scripts/backtest_demo.py SPY QQQ [--plan tiered|fixed] [--target-r 2]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.backtest import BacktestConfig, run, stats  # noqa: E402
from gexlab.costs import IBKRProCosts  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402

VARIANTS = {
    "BOS only, 2R": dict(target_r=2.0),
    "BOS only, hold to EOD": dict(target_r=None),
    "BOS+CHOCH, 2R": dict(target_r=2.0, events_long=("BOS_UP", "CHOCH_UP"),
                          events_short=("BOS_DN", "CHOCH_DN")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", default=["SPY", "QQQ"])
    ap.add_argument("--plan", default="tiered")
    a = ap.parse_args()
    rows = []
    for sym in a.symbols:
        bars = detect_structure(yahoo.fetch_bars(sym, "5m", "60d"), 3, 3)
        for name, kw in VARIANTS.items():
            cfg = BacktestConfig(costs=IBKRProCosts(plan=a.plan), **kw)
            tr, eq = run(bars, cfg)
            s = stats(tr, eq, cfg.equity)
            s.pop("exit_reasons", None)
            rows.append({"symbol": sym, "variant": name, **s})
        print(f"{sym}: {bars.index[0].date()} .. {bars.index[-1].date()}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
