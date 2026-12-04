"""Backtest the person's wall trade: long at the Put Wall, target the Call Wall (gexlab/walls.py).

Compares four sources of the Put Wall level:
  open      : walls computed at the open (data_cache/daily_gex/<SYM>.csv)
  intraday  : walls recomputed at every 5m bar close (OI + open IV fixed, spot/time updated)
  ctrl_-1%  : the open Put Wall moved 1% lower   } control: same mechanics at a level that
  ctrl_+1%  : the open Put Wall moved 1% higher  } is NOT a GEX wall
x confirmation (reclaim / structure) x target (Call Wall / 2R), split in-sample 2024-2025
vs out-of-sample 2026, plus by the sign of the open Net GEX.
If walls matter, "open"/"intraday" should beat the controls.

Needs the ThetaData per-day cache (data_cache/thetadata, from build_daily_gex.py) for the
intraday levels; they are cached in data_cache/intraday_levels/<SYM>.csv.gz (first run is slow).

Usage:
  python scripts/wall_study.py --start 20240101
  python scripts/wall_study.py --symbols SPY QQQ --start 20240101
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.backtest import run  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402
from gexlab.walls import intraday_levels, wall_signals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NY = "America/New_York"


def load_intraday_levels(sym: str, bars: pd.DataFrame, gday: pd.DataFrame, verbose=True) -> pd.DataFrame:
    from gexlab.data import thetadata as td

    f = ROOT / "data_cache" / "intraday_levels" / f"{sym}.csv.gz"
    have = pd.DataFrame()
    if f.exists():
        have = pd.read_csv(f)
        have.index = pd.to_datetime(have.pop("time"), utc=True).tz_convert(NY)
    done_days = set(have.index.date) if len(have) else set()
    dates = list(gday.index)
    new = []
    for j, (day, b) in enumerate(bars.groupby(bars.index.date)):
        if day in done_days:
            continue
        ts = pd.Timestamp(day)
        k = gday.index.searchsorted(ts)
        if k == 0 or k >= len(dates) or dates[k] != ts:
            continue
        oc = td.open_chain(sym, ts.strftime("%Y%m%d"), dates[k - 1].strftime("%Y%m%d"))
        if oc is None:
            continue
        chain, spot = oc
        new.append(intraday_levels(chain, spot, b))
        if verbose and len(new) % 100 == 0:
            print(f"  {sym}: intraday levels for {len(new)} new days")
    if new:
        have = pd.concat([have] + new).sort_index()
        f.parent.mkdir(parents=True, exist_ok=True)
        have.rename_axis("time").to_csv(f)
    return have


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    net = t["netR"]
    hold = (pd.to_datetime(t["exit_time"], utc=True) - pd.to_datetime(t["entry_time"], utc=True)).dt.total_seconds() / 60
    return {"n": len(t), "win%": round((net > 0).mean() * 100, 1), "grossR": round(t["grossR"].mean(), 3),
            "costR": round(t["costR"].mean(), 3), "netR": round(net.mean(), 3),
            "t": round(net.mean() / net.std() * np.sqrt(len(net)), 2) if len(net) > 2 else np.nan,
            "target%": round((t["reason"] == "target").mean() * 100, 1),
            "stop%": round((t["reason"] == "stop").mean() * 100, 1), "hold_min": round(hold.median())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--oos", default="20260101")
    ap.add_argument("--tol-bps", type=float, default=10.0)
    ap.add_argument("--no-intraday", action="store_true", help="skip intraday levels (no ThetaData cache needed)")
    a = ap.parse_args()
    from gexlab.data import ibkr

    start = pd.Timestamp(a.start)
    parts = []
    for s in a.symbols:
        f = Path(a.gex_dir) / f"{s}.csv"
        raw = ibkr.load_bars(s, start.strftime("%Y-%m-%d"))
        if raw.empty or not f.exists():
            print(f"skip {s}")
            continue
        gday = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
        b = detect_structure(raw, 3, 3)
        d = pd.Series(b.index.date, index=b.index)
        g = gday.copy()
        g.index = g.index.date
        open_lv = pd.DataFrame({"put_wall": d.map(g["put_wall"]), "call_wall": d.map(g["call_wall"])},
                               index=b.index).astype(float)
        sources = {"open": (open_lv, 0.0), "ctrl_-1%": (open_lv, -0.01), "ctrl_+1%": (open_lv, 0.01)}
        if not a.no_intraday:
            sources["intraday"] = (load_intraday_levels(s, raw, gday), 0.0)
        sign = d.map(np.sign(g["net_gex"]))
        for src, (lv, shift) in sources.items():
            if lv.empty:
                continue
            for confirm in ("reclaim", "structure"):
                for tgt in ("call_wall", "2R"):
                    sg = wall_signals(b, lv, confirm=confirm, target=tgt, tol_bps=a.tol_bps, level_shift=shift)
                    if sg.empty:
                        continue
                    tr, _ = run(b, v1.config(target_r=2.0, max_trades_per_day=1, allow_short=False), signals=sg)
                    if tr.empty:
                        continue
                    risk = (tr["entry"] - tr["stop"]).abs() * tr["shares"]
                    et = pd.to_datetime(tr["entry_time"], utc=True).dt.tz_convert(NY)
                    tr = tr.assign(symbol=s, source=src, confirm=confirm, target_kind=tgt,
                                   grossR=tr["gross"] / risk, costR=tr["costs"] / risk, netR=tr["pnl"] / risk,
                                   period=np.where(et >= pd.Timestamp(a.oos).tz_localize(NY), "OOS", "IS"),
                                   gex_sign=np.where(et.dt.date.map(lambda x: g["net_gex"].get(x, np.nan)) < 0,
                                                     "GEX<0", "GEX>=0"))
                    parts.append(tr)
        print(f"done {s}")

    t = pd.concat(parts, ignore_index=True)
    out = ROOT / "data_cache" / "study"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "trades_walls.csv", index=False)
    pd.set_option("display.width", 250)
    keys = ["source", "confirm", "target_kind"]
    rows = []
    for k, grp in t.groupby(keys):
        for per in ("IS", "OOS"):
            rows.append({**dict(zip(keys, k)), "period": per, **summary(grp[grp["period"] == per])})
    print("\n=== Put Wall long, target Call Wall or 2R (R per trade; t > 2 would be meaningful) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    rows = []
    for k, grp in t.groupby(keys + ["gex_sign"]):
        rows.append({**dict(zip(keys + ["gex_sign"], k)), **summary(grp)})
    print("\n=== same, all years, split by open Net GEX sign ===")
    print(pd.DataFrame(rows).to_string(index=False))
    m = (t["source"].isin(["open", "intraday"])) & (t["confirm"] == "reclaim") & (t["target_kind"] == "call_wall")
    print("\n=== per symbol: reclaim + Call Wall target ===")
    print(t[m].groupby(["source", "symbol"]).apply(lambda x: pd.Series(summary(x))).unstack(0).to_string())


if __name__ == "__main__":
    main()
