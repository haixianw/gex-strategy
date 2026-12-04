"""Does the GEX regime filter improve strategy v1? Per-symbol and per-group comparison.

For each symbol, strategy v1 (FVG after BOS) is run on its own over the IBKR 5m bars
with four day filters:
  none        : every day
  neg_low20   : net GEX < 0 and in the lowest 20% of its trailing 252-day history
  low20       : lowest 20% of its own history (sign ignored)
  high80      : highest 20% (contrast: strong positive-gamma days)
Each per-symbol run is margin-like (long+short) so it measures SIGNAL QUALITY in R units,
independent of the cash-account constraints. Then the 1-position portfolio is run per filter
in the cash setup the person can actually trade (long + inverse ETF for SPY/QQQ/IWM).

Usage:
  python scripts/gex_filter_study.py --gex-dir data_cache/daily_gex --start 20240101
Trades are saved to data_cache/study/trades_<filter>.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.backtest import run, stats  # noqa: E402
from gexlab.portfolio import run_portfolio  # noqa: E402
from gexlab.regime import to_bar_allow, trailing_percentile  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ETFS = {"SPY", "QQQ", "IWM"}


def day_filters(g: pd.DataFrame) -> dict[str, pd.Series]:
    pct = trailing_percentile(g["net_gex"], 252)
    neg = g["net_gex"] < 0
    return {
        "none": pd.Series(True, index=g.index),
        "neg_low20": ((pct <= 0.2) & neg).fillna(False),
        "low20": (pct <= 0.2).fillna(False),
        "high80": (pct >= 0.8).fillna(False),
    }


def r_summary(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"n": 0, "win%": np.nan, "avgR": np.nan, "sumR": 0.0, "PF": np.nan}
    r = tr["r_multiple"]
    loss = -r[r <= 0].sum()
    return {"n": len(r), "win%": round((r > 0).mean() * 100, 1), "avgR": round(r.mean(), 3),
            "sumR": round(r.sum(), 1), "PF": round(r[r > 0].sum() / loss, 2) if loss > 0 else np.inf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="data_cache/study")
    a = ap.parse_args()
    from gexlab.data import ibkr

    names = ["none", "neg_low20", "low20", "high80"]
    per_sym, all_trades = [], {k: [] for k in names}
    bars, sigs, allows = {}, {}, {k: {} for k in names}
    start = pd.Timestamp(a.start).strftime("%Y-%m-%d")
    for s in a.symbols:
        f = Path(a.gex_dir) / f"{s}.csv"
        raw = ibkr.load_bars(s, start, a.end)
        if raw.empty or not f.exists():
            print(f"skip {s}: bars={len(raw)} gex_file={f.exists()}")
            continue
        g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
        b = detect_structure(raw, 3, 3)
        sg, base = v1.signals(b)
        bars[s], sigs[s] = b, sg
        for k, ok in day_filters(g).items():
            al = base & to_bar_allow(b.index, ok)
            allows[k][s] = al
            tr, _ = run(b, v1.config(), allow=al, signals=sg)
            if len(tr):
                tr["symbol"] = s
                all_trades[k].append(tr)
            per_sym.append({"symbol": s, "filter": k, "days": int(ok[ok.index >= start].sum()),
                            **r_summary(tr)})
        print(f"done {s}")

    pd.set_option("display.width", 250)
    ps = pd.DataFrame(per_sym)
    print("\n=== per symbol (R units, margin-like long+short) ===")
    print(ps.pivot(index="symbol", columns="filter", values=["n", "avgR", "PF"])
            .reindex(columns=names, level=1).to_string())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in names:
        tr = pd.concat(all_trades[k]) if all_trades[k] else pd.DataFrame()
        tr.to_csv(out / f"trades_{k}.csv", index=False)
        if tr.empty:
            continue
        for grp, m in [("ETF", tr["symbol"].isin(ETFS)), ("stocks", ~tr["symbol"].isin(ETFS)),
                       ("all", tr["symbol"].notna())]:
            for side, sm in [("long", tr["dir"] == 1), ("short", tr["dir"] == -1), ("both", tr["dir"] != 0)]:
                rows.append({"filter": k, "group": grp, "side": side, **r_summary(tr[m & sm])})
        tr["year"] = pd.to_datetime(tr["entry_time"], utc=True).dt.year
        for y, t in tr.groupby("year"):
            rows.append({"filter": k, "group": f"year {y}", "side": "both", **r_summary(t)})
    print("\n=== by group / side / year ===")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 1-position portfolio, cash account (long + SH/PSQ/RWM for index shorts), $4,000 ===")
    prow = []
    for k in names:
        al = {s: x.assign(short=x["short"] & (s in ETFS)) for s, x in allows[k].items()}
        cfg = v1.config(cash_account=True, short_via_inverse_etf=True)
        tr, eq = run_portfolio(bars, sigs, al, cfg)
        st = stats(tr, eq, cfg.equity)
        st.pop("exit_reasons", None)
        prow.append({"filter": k, **st})
    print(pd.DataFrame(prow).to_string(index=False))


if __name__ == "__main__":
    main()
