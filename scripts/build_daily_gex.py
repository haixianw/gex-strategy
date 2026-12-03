"""Build daily open-GEX history for the universe with ThetaData (Theta Terminal must be running).

Usage: python scripts/build_daily_gex.py 20230101 20261130 [SYMBOL ...] [--workers 2]
Writes data_cache/daily_gex/<SYMBOL>.csv ; re-runs reuse the per-day cache.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import thetadata as td  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402


def main():
    args = sys.argv[1:]
    workers = 4
    if "--workers" in args:
        k = args.index("--workers")
        workers = int(args[k + 1])
        del args[k:k + 2]
    start, end, *syms = args
    out = Path(__file__).resolve().parents[1] / "data_cache" / "daily_gex"
    out.mkdir(parents=True, exist_ok=True)
    for s in syms or UNIVERSE:
        print(f"== {s}: downloading ({workers} parallel requests) ...")
        td.prefetch_daily(s, start, end, workers=workers)
        df = td.daily_gex_history(s, start, end, verbose=False)
        if len(df):
            df.to_csv(out / f"{s}.csv")
            print(f"== {s}: {len(df)} days -> {out / (s + '.csv')}  "
                  f"(net GEX < 0 on {(df['net_gex'] < 0).mean():.0%} of days)")


if __name__ == "__main__":
    main()
