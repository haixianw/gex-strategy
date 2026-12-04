"""Does the open Net GEX predict the KIND of day? (no entry rule needed)

For every symbol-day since --start, from the 5m IBKR bars:
  range_rel  : (high - low) of the session / mean range of the previous 20 sessions
  trend      : |close - open| / (high - low)   (1 = closes at an extreme, 0 = round trip)
  cont       : 1 if the 10:30->close move has the same sign as the 09:30->10:30 move
  orb_R      : simple 30-min opening-range breakout, one trade per day, gross R:
               first 5m CLOSE above the 09:30-10:00 high (below the low) after 10:00 ->
               enter next bar open, stop at the other side of the range, exit at stop or 15:55.
  orb_netR   : orb_R after IBKR Pro tiered costs, sized as full $4,000 cash per trade.
Days are grouped by the GEX percentile vs the symbol's own trailing 252 days
(quintiles; Q1 = lowest) and by sign. If negative-GEX days really are trend days,
Q1 should show higher range_rel, trend, cont and orb_R than Q5.

Usage:
  python scripts/gex_daytype_study.py --gex-dir data_cache/daily_gex --start 20240101
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.costs import IBKRProCosts  # noqa: E402
from gexlab.regime import trailing_percentile  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ETFS = {"SPY", "QQQ", "IWM"}


def day_stats(b: pd.DataFrame, costs: IBKRProCosts, equity: float = 4000.0) -> dict | None:
    if len(b) < 60:  # skip half days
        return None
    t = b.index.strftime("%H:%M")
    o, h, l, c = b["open"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    rng = h.max() - l.min()
    if rng <= 0:
        return None
    k1030 = np.searchsorted(t, "10:30")
    first, rest = c[k1030 - 1] - o[0], c[-1] - c[k1030 - 1]
    out = {"range": rng / o[0], "trend": abs(c[-1] - o[0]) / rng,
           "cont": float(np.sign(first) == np.sign(rest)) if first != 0 and rest != 0 else np.nan,
           "oc_ret": c[-1] / o[0] - 1, "orb_R": np.nan, "orb_netR": np.nan, "orb_dir": 0}
    k10 = np.searchsorted(t, "10:00")
    orh, orl = h[:k10].max(), l[:k10].min()
    for i in range(k10, len(b) - 1):
        d = 1 if c[i] > orh else -1 if c[i] < orl else 0
        if d == 0 or t[i] >= "15:30":
            continue
        entry, stop = o[i + 1], (orl if d == 1 else orh)
        risk = (entry - stop) * d
        if risk <= 0:
            break
        exit_ = c[-1]
        for j in range(i + 1, len(b)):
            if (l[j] <= stop) if d == 1 else (h[j] >= stop):
                gap = (o[j] < stop) if d == 1 else (o[j] > stop)
                exit_ = o[j] if (gap and j > i + 1) else stop
                break
        sh = max(int(equity / entry), 1)
        cost = costs.total(sh, entry, "buy" if d == 1 else "sell") + costs.total(sh, exit_, "sell" if d == 1 else "buy")
        out.update(orb_R=d * (exit_ - entry) / risk, orb_netR=(d * (exit_ - entry) * sh - cost) / (risk * sh),
                   orb_dir=d)
        break
    return out


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return round(x.mean() / x.std() * np.sqrt(len(x)), 2) if len(x) > 2 and x.std() > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--out", default="data_cache/study")
    a = ap.parse_args()
    from gexlab.data import ibkr

    costs = IBKRProCosts()
    rows = []
    start = pd.Timestamp(a.start)
    for s in a.symbols:
        f = Path(a.gex_dir) / f"{s}.csv"
        raw = ibkr.load_bars(s, (start - pd.Timedelta(days=45)).strftime("%Y-%m-%d"))
        if raw.empty or not f.exists():
            print(f"skip {s}")
            continue
        g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
        g["pct"] = trailing_percentile(g["net_gex"], 252)
        g.index = g.index.date
        recs = []
        for day, b in raw.groupby(raw.index.date):
            st = day_stats(b, costs)
            if st:
                recs.append({"date": day, **st})
        d = pd.DataFrame(recs).set_index("date")
        d["range_rel"] = d["range"] / d["range"].rolling(20).mean().shift(1)
        d = d.join(g[["net_gex", "pct"]], how="inner")
        d = d[(pd.to_datetime(d.index) >= start) & d["pct"].notna() & d["range_rel"].notna()]
        d["symbol"] = s
        rows.append(d)
        print(f"done {s}: {len(d)} days")

    t = pd.concat(rows)
    t["Q"] = pd.cut(t["pct"], [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
    t["neg"] = np.where(t["net_gex"] < 0, "GEX<0", "GEX>=0")
    t["group"] = np.where(t["symbol"].isin(ETFS), "ETF", "stocks")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "daytype.csv")

    def table(by):
        r = t.groupby(by, observed=True).agg(
            days=("range_rel", "size"), range_rel=("range_rel", "mean"), trend=("trend", "mean"),
            cont=("cont", "mean"), orb_trades=("orb_R", "count"), orb_R=("orb_R", "mean"),
            orb_netR=("orb_netR", "mean"), orb_t=("orb_netR", tstat))
        return r.round(3)

    pd.set_option("display.width", 250)
    print("\n=== by GEX quintile (own trailing 252d) ===")
    print(table(["Q"]).to_string())
    print("\n=== by quintile x ETF/stocks ===")
    print(table(["group", "Q"]).to_string())
    print("\n=== by sign x ETF/stocks ===")
    print(table(["group", "neg"]).to_string())
    print("\n=== Q1 low & GEX<0, ORB by direction and year ===")
    q = t[(t["Q"] == "Q1 low") & (t["neg"] == "GEX<0") & (t["orb_dir"] != 0)].copy()
    q["year"] = pd.to_datetime(q.index).year
    q["side"] = np.where(q["orb_dir"] == 1, "long", "short")
    print(q.groupby(["side", "year"]).agg(n=("orb_netR", "size"), orb_R=("orb_R", "mean"),
                                         orb_netR=("orb_netR", "mean"), t=("orb_netR", tstat)).round(3).to_string())


if __name__ == "__main__":
    main()
