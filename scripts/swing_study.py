"""Daily swing study: buy pullbacks in an uptrend, hold a few days, and does GEX help?

Data: daily bars built from the IBKR 5m cache (regular hours) + data_cache/daily_gex.
Main rule (fixed in advance, classic): close > SMA200, RSI(2) < 10 -> buy next open;
sell next open after close > SMA5, or after 10 days. Long only (cash account).

Prints
 1) the rule grid (entry RSI, exit, stop, trend) per trade, in-sample 2024-25 vs out-of-sample 2026
 2) main rule by GEX at the entry day's open (quintile of own trailing 252 days, sign)
 3) $4,000 cash-account portfolios (2 positions, T+1 settlement, IBKR costs) with GEX variants,
    vs buy-and-hold SPY over the same period
Usage:
  python scripts/swing_study.py --start 2024-01-01
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.costs import IBKRProCosts  # noqa: E402
from gexlab.regime import trailing_percentile  # noqa: E402
from gexlab.swing import daily_from_5m, portfolio, symbol_trades  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QL = ["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]


def load_daily(sym: str) -> pd.DataFrame:
    from gexlab.data import ibkr

    b = ibkr.load_bars(sym)
    return daily_from_5m(b) if len(b) else pd.DataFrame()


def per_trade(t: pd.DataFrame, notional: float = 2000.0, costs: IBKRProCosts | None = None) -> dict:
    if t.empty:
        return {"n": 0}
    costs = costs or IBKRProCosts()
    sh = (notional / t["entry"]).astype(int).clip(lower=1)
    cost_pct = np.array([(costs.total(s, e, "buy") + costs.total(s, x, "sell")) / (s * e)
                         for s, e, x in zip(sh, t["entry"], t["exit"])])
    net = t["ret"] - cost_pct
    return {"n": len(t), "win%": round((net > 0).mean() * 100, 1),
            "avg_gross%": round(t["ret"].mean() * 100, 3), "avg_cost%": round(cost_pct.mean() * 100, 3),
            "avg_net%": round(net.mean() * 100, 3),
            "t": round(net.mean() / net.std() * np.sqrt(len(net)), 2) if len(net) > 2 else np.nan,
            "avg_win%": round(net[net > 0].mean() * 100, 2) if (net > 0).any() else np.nan,
            "avg_loss%": round(net[net <= 0].mean() * 100, 2) if (net <= 0).any() else np.nan,
            "worst%": round(net.min() * 100, 2), "hold_d": round(t["hold_days"].mean(), 1)}


def yearly(eq: pd.Series, start_eq: float) -> dict:
    ends = eq.groupby(eq.index.year).last()
    base = pd.Series([start_eq] + list(ends.iloc[:-1]), index=ends.index)
    return {f"{y}%": round((ends[y] / base[y] - 1) * 100, 1) for y in ends.index}


def stats(tk: pd.DataFrame, eq: pd.Series, start_eq: float) -> dict:
    if tk.empty:
        return {"trades": 0}
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = (eq / eq.cummax() - 1).min()
    dr = eq.pct_change().dropna()
    return {"trades": len(tk), "win%": round((tk["pnl"] > 0).mean() * 100, 1),
            "total%": round((eq.iloc[-1] / start_eq - 1) * 100, 1),
            "per_year%": round(((eq.iloc[-1] / start_eq) ** (1 / yrs) - 1) * 100, 1),
            "maxDD%": round(dd * 100, 1),
            "sharpe": round(dr.mean() / dr.std() * np.sqrt(252), 2) if dr.std() > 0 else np.nan,
            "costs$": round(tk["costs"].sum(), 0), "worst$": round(tk["pnl"].min(), 0),
            **yearly(eq, start_eq)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--oos", default="2026-01-01")
    ap.add_argument("--gex-dir", default=str(ROOT / "data_cache" / "daily_gex"))
    a = ap.parse_args()
    start, oos = pd.Timestamp(a.start), pd.Timestamp(a.oos)

    daily, gex = {}, {}
    for s in a.symbols:
        d = load_daily(s)
        if d.empty:
            print(f"skip {s}: no bars")
            continue
        daily[s] = d
        f = Path(a.gex_dir) / f"{s}.csv"
        if f.exists():
            g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
            g["pct"] = trailing_percentile(g["net_gex"], 252)
            gex[s] = g
    print(f"{len(daily)} symbols with bars, {len(gex)} with GEX")

    # 1) rule grid
    grid = []
    for trend in (200, 50):
        for entry_rsi in (10, 5):
            for ex in ("sma5", "rsi70"):
                for stop in (None, 2.5):
                    parts = []
                    for s, d in daily.items():
                        t = symbol_trades(d, entry_rsi, ex, 10, stop, trend)
                        if len(t):
                            parts.append(t.assign(symbol=s))
                    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                    t = t[t["entry_date"] >= start]
                    for per, m in (("IS", t["entry_date"] < oos), ("OOS", t["entry_date"] >= oos)):
                        grid.append({"trend": f"SMA{trend}", "rsi2<": entry_rsi, "exit": ex,
                                     "stop": f"{stop}ATR" if stop else "none", "period": per, **per_trade(t[m])})
    pd.set_option("display.width", 250)
    print("\n=== 1) rule grid, per trade (net = after IBKR costs on a ~$2,000 position) ===")
    print(pd.DataFrame(grid).to_string(index=False))

    # 2) main rule by GEX
    parts = []
    for s, d in daily.items():
        t = symbol_trades(d, 10, "sma5", 10, None, 200)
        if len(t):
            parts.append(t.assign(symbol=s))
    main_t = pd.concat(parts, ignore_index=True)
    main_t = main_t[main_t["entry_date"] >= start].reset_index(drop=True)
    pct, neg = [], []
    for _, r in main_t.iterrows():
        g = gex.get(r["symbol"])
        if g is not None and r["entry_date"] in g.index:
            pct.append(g.at[r["entry_date"], "pct"])
            neg.append(g.at[r["entry_date"], "net_gex"] < 0)
        else:
            pct.append(np.nan)
            neg.append(np.nan)
    main_t["pct"] = pct
    main_t["neg"] = neg
    main_t["Q"] = pd.cut(main_t["pct"], [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0], labels=QL)
    main_t["period"] = np.where(main_t["entry_date"] >= oos, "OOS", "IS")
    rows = []
    for (q, per), g in main_t.groupby(["Q", "period"], observed=True):
        rows.append({"GEX": q, "period": per, **per_trade(g)})
    for per, g in main_t.groupby("period"):
        rows.append({"GEX": "no GEX data", "period": per, **per_trade(g[g["pct"].isna()])})
        rows.append({"GEX": "GEX<0", "period": per, **per_trade(g[g["neg"] == True])})  # noqa: E712
    print("\n=== 2) main rule (SMA200, RSI2<10, exit close>SMA5, max 10 days), by GEX at entry ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # 3) portfolios
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    variants = {
        "all signals": (main_t, None),
        "skip high GEX (Q5)": (main_t[main_t["Q"] != "Q5 high"], None),
        "only low GEX (Q1-Q2)": (main_t[main_t["Q"].isin(["Q1 low", "Q2"])], None),
        "only GEX<0": (main_t[main_t["neg"] == True], None),  # noqa: E712
        "only GEX<0 and Q1-Q2": (main_t[(main_t["neg"] == True) & main_t["Q"].isin(["Q1 low", "Q2"])], None),  # noqa: E712
        "low GEX -> half size": (main_t, pd.Series(np.where(main_t["Q"] == "Q1 low", 0.5, 1.0), index=main_t.index)),
    }
    prow = []
    for name, (t, mult) in variants.items():
        for mp in (1, 2, 3):  # mult (if any) is indexed like main_t, and t keeps main_t's index
            tk, eq = portfolio(t, 4000.0, mp, size_mult=mult, closes=closes)
            prow.append({"variant": name, "max_pos": mp, **stats(tk, eq, 4000.0)})
    spy = closes.get("SPY")
    if spy is not None:
        sp = spy[spy.index >= start].dropna()
        dd = (sp / sp.cummax() - 1).min()
        prow.append({"variant": "buy & hold SPY", "max_pos": "-", "total%": round((sp.iloc[-1] / sp.iloc[0] - 1) * 100, 1),
                     "maxDD%": round(dd * 100, 1)})
    print("\n=== 3) $4,000 cash account (T+1 settlement, IBKR costs), main rule ===")
    print(pd.DataFrame(prow).to_string(index=False))
    out = ROOT / "data_cache" / "study"
    out.mkdir(parents=True, exist_ok=True)
    main_t.to_csv(out / "swing_trades.csv", index=False)
    print(f"\nall main-rule trades: {out / 'swing_trades.csv'}")


if __name__ == "__main__":
    main()
