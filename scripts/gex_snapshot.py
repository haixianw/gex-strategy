"""Print a GEX snapshot for SPY/QQQ from CBOE's free delayed chain.

Usage:  python scripts/gex_snapshot.py SPY [--max-dte 60] [--model call_pos_put_neg|all_short]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import gex  # noqa: E402
from gexlab.data import cboe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", default="SPY")
    ap.add_argument("--max-dte", type=float, default=None)
    ap.add_argument("--model", default="call_pos_put_neg")
    a = ap.parse_args()
    chain, spot, ts = cboe.fetch(a.symbol)
    s, by_strike, _ = gex.compute(chain, spot, ts, sign_model=a.model, max_dte=a.max_dte)
    print(f"{a.symbol}  as of {ts}  spot {spot:.2f}  contracts used {s.n_contracts}")
    print(f"  Net GEX     : {s.net_gex/1e9:+.3f} B$ per 1% move")
    print(f"  Call / Put  : {s.call_gex/1e9:+.3f} / {s.put_gex/1e9:+.3f} B$")
    print(f"  Gamma Flip  : {s.gamma_flip}")
    print(f"  Call Wall   : {s.call_wall}    Put Wall: {s.put_wall}")
    print(f"  Spot vs flip: {'ABOVE (positive-gamma side)' if s.gamma_flip and spot > s.gamma_flip else 'BELOW (negative-gamma side)' if s.gamma_flip else 'no flip in range'}")
    top = by_strike.reindex(by_strike["net_gex"].abs().sort_values(ascending=False).index).head(10)
    print("\nTop 10 strikes by |net GEX| (M$):")
    print((top.set_index("strike") / 1e6).round(1).to_string())


if __name__ == "__main__":
    main()
