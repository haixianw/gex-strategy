"""Universe backtest: FVG-after-BOS, pick the biggest gap (in ATR units) across symbols,
optionally only on each symbol's extreme-negative-GEX days.

Usage:
  python scripts/universe_backtest.py                       # Yahoo 60d bars, no GEX filter
  python scripts/universe_backtest.py --gex-dir data_cache/daily_gex --max-pct 0.2
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.backtest import stats  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.fvg import after_bos_filter  # noqa: E402
from gexlab.portfolio import run_portfolio  # noqa: E402
from gexlab.regime import daily_regime, to_bar_allow  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--gex-dir", default=None)
    ap.add_argument("--max-pct", type=float, default=0.2)
    ap.add_argument("--allow-positive", action="store_true",
                    help="percentile only: do not require net GEX < 0")
    ap.add_argument("--bars", choices=["yahoo", "ibkr"], default="yahoo",
                    help="ibkr = multi-year cache from scripts/download_ibkr_bars.py")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    a = ap.parse_args()

    bars, sigs, allow = {}, {}, {}
    for s in a.symbols:
        try:
            if a.bars == "ibkr":
                from gexlab.data import ibkr
                raw = ibkr.load_bars(s, a.start, a.end)
                if raw.empty:
                    print(f"skip {s}: no cached IBKR bars")
                    continue
            else:
                raw = yahoo.fetch_bars(s, "5m", "60d")
            b = detect_structure(raw, 3, 3)
        except Exception as e:  # noqa: BLE001
            print(f"skip {s}: {e}")
            continue
        sg, al = v1.signals(b)
        if a.gex_dir:
            f = Path(a.gex_dir) / f"{s}.csv"
            if not f.exists():
                continue
            g = pd.read_csv(f, index_col="date", parse_dates=True)
            al = al & to_bar_allow(b.index, daily_regime(g, a.max_pct, require_negative=not a.allow_positive))
        bars[s], sigs[s], allow[s] = b, sg, al
    print(f"universe: {list(bars)}")

    variants = {
        "margin-like, long+short, 1 position at a time": dict(),
        "cash, long + inverse ETF, full cash per trade": dict(cash_account=True, short_via_inverse_etf=True),
        "cash, long + inverse ETF, 1/3 cash per trade": dict(cash_account=True, short_via_inverse_etf=True,
                                                            max_position_frac=1 / 3),
        "cash, long only, full cash per trade": dict(cash_account=True, allow_short=False),
    }
    # In a cash account short signals can only be expressed with a 1x inverse ETF,
    # which exists for the index ETFs (SH, PSQ, RWM) but not for single stocks.
    inverse_ok = {"SPY", "QQQ", "IWM"}
    allow_cash = {s: al.assign(short=al["short"] & (s in inverse_ok)) for s, al in allow.items()}
    rows = []
    for name, kw in variants.items():
        cfg = v1.config(**kw)
        al = allow_cash if kw.get("short_via_inverse_etf") else allow
        tr, eq = run_portfolio(bars, sigs, al, cfg)
        st = stats(tr, eq, cfg.equity)
        st.pop("exit_reasons", None)
        top = tr["symbol"].value_counts().head(4).to_dict() if len(tr) else {}
        rows.append({"variant": name, **st, "most_traded": top})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
