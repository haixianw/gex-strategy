"""Print a GEX snapshot for SPY/QQQ.

Usage:
  python scripts/gex_snapshot.py SPY --source ibkr --port 7496 --max-dte 30   # from TWS (recommended)
  python scripts/gex_snapshot.py SPY --source cboe --max-dte 60               # CBOE free delayed JSON
Options: --model call_pos_put_neg|all_short  --strike-range 0.08  --delayed (IBKR delayed data)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import gex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", default="SPY")
    ap.add_argument("--max-dte", type=float, default=None)
    ap.add_argument("--model", default="call_pos_put_neg")
    ap.add_argument("--source", choices=["ibkr", "cboe"], default="ibkr")
    ap.add_argument("--port", type=int, default=7497, help="TWS live 7496 / paper 7497; Gateway 4001 / 4002")
    ap.add_argument("--strike-range", type=float, default=0.08)
    ap.add_argument("--delayed", action="store_true", help="use IBKR delayed market data")
    a = ap.parse_args()
    if a.source == "ibkr":
        from gexlab.data import ibkr
        chain, spot, ts = ibkr.fetch_chain(a.symbol, port=a.port, max_dte=int(a.max_dte or 30),
                                           strike_range=a.strike_range,
                                           market_data_type=3 if a.delayed else 1)
        out = Path(__file__).resolve().parents[1] / "data_cache"
        out.mkdir(exist_ok=True)
        f = out / f"{a.symbol}_chain_{ts:%Y%m%d_%H%M}.csv"
        chain.to_csv(f, index=False)
        print(f"saved raw chain -> {f}")
    else:
        from gexlab.data import cboe
        chain, spot, ts = cboe.fetch(a.symbol)
    s, by_strike, _ = gex.compute(chain, spot, ts, sign_model=a.model, max_dte=a.max_dte,
                                  strike_range=a.strike_range)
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
