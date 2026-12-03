"""Backtest the FVG retracement entry on recent Yahoo 5m bars (no GEX filter yet).

Usage: python scripts/fvg_backtest.py SPY QQQ
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.backtest import BacktestConfig, run, stats  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.fvg import fvg_signals  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402

VARIANTS = {
    "FVG long+short, stop=1st candle, 2R": dict(),
    "FVG long only": dict(shorts=False),
    "FVG stop=gap bottom": dict(stop="gap_bottom"),
    "FVG entry=gap middle": dict(entry="mid"),
    "FVG with BOS trend": dict(trend_filter=True),
}


def main():
    syms = sys.argv[1:] or ["SPY", "QQQ"]
    rows = []
    for sym in syms:
        bars = detect_structure(yahoo.fetch_bars(sym, "5m", "60d"), 3, 3)
        for name, kw in VARIANTS.items():
            kw = dict(kw)
            trend_filter = kw.pop("trend_filter", False)
            sig = fvg_signals(bars, **kw)
            allow = None
            if trend_filter:  # only trade gaps in the direction of the current BOS/CHOCH trend
                allow = pd.DataFrame({"long": bars["trend"] == 1, "short": bars["trend"] == -1})
            cfg = BacktestConfig()
            tr, eq = run(bars, cfg, allow=allow, signals=sig)
            s = stats(tr, eq, cfg.equity)
            s.pop("exit_reasons", None)
            rows.append({"symbol": sym, "variant": name, "gaps": len(sig), **s})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
