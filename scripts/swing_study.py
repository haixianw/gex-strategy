"""Daily swing study: buy pullbacks in an uptrend, hold a few days, and does GEX help?

Data: daily bars built from the IBKR 5m cache (regular hours) + data_cache/daily_gex.
Main rule (fixed in advance, classic): close > SMA200, RSI(2) < 10 -> buy next open;
sell next open after close > SMA5, or after 10 days. Long only (cash account).

Prints
 1) the rule grid (entry RSI, exit, stop, trend) per trade, in-sample 2024-25 vs out-of-sample 2026
 2) main rule by group (ETF / hot stock / broad stock), earnings rule on/off, GEX sign; 2b) GEX quintile
 3) $4,000 cash-account portfolios (1-3 positions, T+1 settlement, IBKR costs): all signals vs GEX<0,
    each with and without the earnings rule, vs buy-and-hold SPY over the same period
Earnings rule: no entry within 5 sessions before a report; holdings sold at the close before it
(needs data_cache/earnings/earnings.csv from scripts/download_earnings.py).
Usage:
  python scripts/swing_study.py --start 2024-01-01                 # 49 "hot" symbols
  python scripts/swing_study.py --set broad --no-grid              # 50 older large caps
  python scripts/swing_study.py --set all --no-grid
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import earnings  # noqa: E402
from gexlab.costs import IBKRProCosts  # noqa: E402
from gexlab.regime import trailing_percentile  # noqa: E402
from gexlab.swing import daily_from_5m, portfolio, symbol_trades  # noqa: E402
from gexlab.universe import BROAD, UNIVERSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QL = ["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]


ETFS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "XLF", "XLE", "TLT", "GLD"}


def load_daily(sym: str) -> pd.DataFrame:
    """Daily bars from the 5-minute cache if we have it, else from data_cache/ibkr_daily."""
    from gexlab.data import ibkr

    b = ibkr.load_bars(sym)
    return daily_from_5m(b) if len(b) else ibkr.load_daily(sym)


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


def build_main(daily, gex, start, oos, earn_table=None):
    """Main-rule trades for all symbols (optionally with the earnings rule) + GEX at entry."""
    parts = []
    for s, d in daily.items():
        gd = earnings.gap_days(earn_table, s) if earn_table is not None else None
        t = symbol_trades(d, 10, "sma5", 10, None, 200, gap_days=gd)
        if len(t):
            parts.append(t.assign(symbol=s, group=group_of(s)))
    t = pd.concat(parts, ignore_index=True)
    t = t[t["entry_date"] >= start].reset_index(drop=True)
    pct, neg = [], []
    for _, r in t.iterrows():
        g = gex.get(r["symbol"])
        if g is not None and r["entry_date"] in g.index:
            pct.append(g.at[r["entry_date"], "pct"])
            neg.append(g.at[r["entry_date"], "net_gex"] < 0)
        else:
            pct.append(np.nan)
            neg.append(np.nan)
    t["pct"] = pct
    t["neg"] = neg
    t["Q"] = pd.cut(t["pct"], [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0], labels=QL)
    t["period"] = np.where(t["entry_date"] >= oos, "OOS", "IS")
    return t


RANKS = [("rsi2", "most oversold (RSI2)"), ("atr_pct", "lowest volatility"),
         ("s_gex", "lowest GEX"), ("s_trend", "strongest trend"),
         ("s_gex_rsi", "GEX + RSI2"), ("s_gex_trend", "GEX + trend"), ("s_all", "GEX + RSI2 + trend")]


def add_rank_scores(t: pd.DataFrame) -> pd.DataFrame:
    """Per entry day, percentile-rank each candidate (0 = best) and average the ranks."""
    t = t.copy()
    by = t.groupby("entry_date")
    r_gex = by["pct"].rank(pct=True).fillna(1.0)
    r_rsi = by["rsi2"].rank(pct=True)
    r_trend = by["trend_pct"].rank(pct=True, ascending=False)
    t["s_gex"] = r_gex
    t["s_trend"] = r_trend
    t["s_gex_rsi"] = (r_gex + r_rsi) / 2
    t["s_gex_trend"] = (r_gex + r_trend) / 2
    t["s_all"] = (r_gex + r_rsi + r_trend) / 3
    return t


def group_of(s: str) -> str:
    return "ETF" if s in ETFS else ("broad stock" if s in BROAD else "hot stock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--set", choices=["hot", "broad", "all"], default="hot",
                    help="hot = the 49-symbol UNIVERSE, broad = 50 older large caps (gexlab.universe.BROAD), all = both")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--oos", default="2026-01-01")
    ap.add_argument("--gex-dir", default=str(ROOT / "data_cache" / "daily_gex"))
    ap.add_argument("--random-runs", type=int, default=30, help="random-choice portfolio runs in section 4")
    ap.add_argument("--no-grid", action="store_true", help="skip the 32-variant rule grid")
    a = ap.parse_args()
    start, oos = pd.Timestamp(a.start), pd.Timestamp(a.oos)
    syms = a.symbols or {"hot": UNIVERSE, "broad": BROAD, "all": UNIVERSE + BROAD}[a.set]

    daily, gex = {}, {}
    for s in syms:
        d = load_daily(s)
        if d.empty:
            print(f"skip {s}: no bars (5m cache or data_cache/ibkr_daily)")
            continue
        daily[s] = d
        f = Path(a.gex_dir) / f"{s}.csv"
        if f.exists():
            g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
            g["pct"] = trailing_percentile(g["net_gex"], 252)
            gex[s] = g
    print(f"{len(daily)} symbols with bars, {len(gex)} with GEX")
    et = earnings.load()
    if et.empty:
        print("no earnings table (run scripts/download_earnings.py): earnings-rule rows are skipped")
    else:
        have = sorted(s for s in daily if s not in ETFS and not earnings.gap_days(et, s))
        print(f"earnings table: {len(et)} reports" + (f"; stocks with none: {' '.join(have)}" if have else ""))
    pd.set_option("display.width", 250)

    # 1) rule grid
    if not a.no_grid:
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
        print("\n=== 1) rule grid, per trade (net = after IBKR costs on a ~$2,000 position) ===")
        print(pd.DataFrame(grid).to_string(index=False))

    main_t = build_main(daily, gex, start, oos)
    variants_t = {"no earnings rule": main_t}
    if not et.empty:
        variants_t["skip earnings"] = build_main(daily, gex, start, oos, et)

    # 2) main rule by group / earnings rule / GEX sign
    rows = []
    for ename, t in variants_t.items():
        for (grp, per), g in t.groupby(["group", "period"]):
            rows.append({"earnings": ename, "group": grp, "period": per, "GEX": "all", **per_trade(g)})
            rows.append({"earnings": ename, "group": grp, "period": per, "GEX": "GEX<0",
                         **per_trade(g[g["neg"] == True])})  # noqa: E712
    print("\n=== 2) main rule (SMA200, RSI2<10, exit close>SMA5, max 10 days) by group, earnings rule, GEX sign ===")
    print(pd.DataFrame(rows).to_string(index=False))
    if "skip earnings" in variants_t:
        e = variants_t["skip earnings"]
        print(f"   earnings exits: {(e['reason'] == 'earnings').sum()} trades sold at the close before a report")
    rows = []
    for (q, per), g in main_t.groupby(["Q", "period"], observed=True):
        rows.append({"GEX": q, "period": per, **per_trade(g)})
    print("\n=== 2b) main rule by GEX quintile at entry (no earnings rule) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # 3) portfolios
    closes = pd.DataFrame({s: d["close"] for s, d in daily.items()})
    prow = []
    for ename, t in variants_t.items():
        for name, tt in (("all signals", t), ("only GEX<0", t[t["neg"] == True])):  # noqa: E712
            for mp in (1, 2, 3):
                tk, eq = portfolio(tt, 4000.0, mp, closes=closes)
                prow.append({"variant": f"{name} / {ename}", "max_pos": mp, **stats(tk, eq, 4000.0)})
    spy = closes.get("SPY")
    if spy is not None:
        sp = spy[spy.index >= start].dropna()
        dd = (sp / sp.cummax() - 1).min()
        prow.append({"variant": "buy & hold SPY", "max_pos": "-", "total%": round((sp.iloc[-1] / sp.iloc[0] - 1) * 100, 1),
                     "maxDD%": round(dd * 100, 1)})
    print("\n=== 3) $4,000 cash account (T+1 settlement, IBKR costs), main rule ===")
    print(pd.DataFrame(prow).to_string(index=False))
    # 4) does the choice among same-day signals drive the result? (3 positions)
    rng = np.random.default_rng(0)
    srow = []
    for ename, t in variants_t.items():
        for name, tt in (("all signals", t), ("only GEX<0", t[t["neg"] == True])):  # noqa: E712
            if tt.empty:
                continue
            tt = add_rank_scores(tt)
            for rk, label in RANKS:
                tk, eq = portfolio(tt, 4000.0, 3, closes=closes, rank=rk)
                grp = tk["group"].value_counts(normalize=True).round(2).to_dict() if len(tk) else {}
                srow.append({"variant": f"{name} / {ename}", "choose": label, **stats(tk, eq, 4000.0),
                             "taken_avg%": round(((tk["exit"] / tk["entry"] - 1).mean()) * 100, 2) if len(tk) else np.nan,
                             "mix": " ".join(f"{k}:{v}" for k, v in grp.items())})
            tots = []
            for _ in range(a.random_runs):
                tt["rnd"] = rng.random(len(tt))
                tk, eq = portfolio(tt, 4000.0, 3, closes=closes, rank="rnd")
                tots.append((eq.iloc[-1] / 4000.0 - 1) * 100 if len(eq) else np.nan)
            q = np.nanpercentile(tots, [10, 50, 90]) if tots else [np.nan] * 3
            srow.append({"variant": f"{name} / {ename}", "choose": f"random x{a.random_runs}",
                         "total%": f"p10 {q[0]:.0f} / median {q[1]:.0f} / p90 {q[2]:.0f}"})
    print("\n=== 4) 3 positions: cross-sectional choice among same-day signals (lower score = bought first) ===")
    print("   GEX rank = own trailing-252d percentile at the entry open (no GEX -> last); trend = close/SMA200-1;")
    print("   scores are re-ranked among that day's signals only. Compare the yearly columns, not just total%.")
    print(pd.DataFrame(srow).to_string(index=False))

    out = ROOT / "data_cache" / "study"
    out.mkdir(parents=True, exist_ok=True)
    for ename, t in variants_t.items():
        f = out / f"swing_trades_{a.set}_{'earn' if ename == 'skip earnings' else 'all'}.csv"
        t.to_csv(f, index=False)
        print(f"trades ({ename}): {f}")


if __name__ == "__main__":
    main()
