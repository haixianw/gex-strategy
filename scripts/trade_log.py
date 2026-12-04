"""Readable trade-by-trade log of the cash-account portfolio backtest (strategy v1), plus charts.

  python scripts/trade_log.py                      # GEX filter neg_low20, from 2024-01-01
  python scripts/trade_log.py --filter none
  python scripts/trade_log.py --plot 12            # chart of trade #12 from the last log
  python scripts/trade_log.py --plot 12 --filter none

Writes data_cache/study/trade_log_<filter>.csv (opens in Excel / Numbers),
equity_<filter>.png and trade_<filter>_<N>.png.
Same setup as the portfolio table of gex_filter_study.py: $4,000 cash account, one position
at a time, longs in shares; index short signals executed by buying SH / PSQ / RWM
(the log shows the underlying's prices; P&L includes the extra inverse-ETF cost).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import strategy_v1 as v1  # noqa: E402
from gexlab.portfolio import run_portfolio  # noqa: E402
from gexlab.regime import to_bar_allow, trailing_percentile  # noqa: E402
from gexlab.structure import detect_structure  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_cache" / "study"
NY = "America/New_York"
ETFS = {"SPY": "SH", "QQQ": "PSQ", "IWM": "RWM"}
REASON = {"stop": "止损", "target": "止盈", "eod": "收盘平仓", "end": "回测结束"}


def build(filter_name: str, start: str, gex_dir: str, use_stop: bool = True, target_r: float = 3.0, min_pos: float = 0.0) -> pd.DataFrame:
    from gexlab.data import ibkr

    bars, sigs, allow = {}, {}, {}
    for s in UNIVERSE:
        raw = ibkr.load_bars(s, start)
        f = Path(gex_dir) / f"{s}.csv"
        if raw.empty or not f.exists():
            continue
        b = detect_structure(raw, 3, 3)
        sg, al = v1.signals(b)
        if filter_name == "neg_low20":
            g = pd.read_csv(f, index_col="date", parse_dates=True).sort_index()
            ok = ((trailing_percentile(g["net_gex"], 252) <= 0.2) & (g["net_gex"] < 0)).fillna(False)
            al = al & to_bar_allow(b.index, ok)
        al = al.assign(short=al["short"] & (s in ETFS))
        bars[s], sigs[s], allow[s] = b, sg, al
        print(f"loaded {s}")
    cfg = v1.config(cash_account=True, short_via_inverse_etf=True, use_stop=use_stop, target_r=target_r,
                    min_position_value=min_pos)
    tr, _ = run_portfolio(bars, sigs, allow, cfg)
    et = pd.to_datetime(tr["entry_time"], utc=True).dt.tz_convert(NY)
    xt = pd.to_datetime(tr["exit_time"], utc=True).dt.tz_convert(NY)
    log = pd.DataFrame({
        "编号": np.arange(1, len(tr) + 1),
        "日期": et.dt.strftime("%Y-%m-%d"),
        "标的": tr["symbol"],
        "方向": np.where(tr["dir"] == 1, "买入做多",
                       "做空(买" + tr["symbol"].map(ETFS).fillna("?") + ")"),
        "进场时间": et.dt.strftime("%H:%M"),
        "进场价": tr["entry"].round(2),
        "止损价": tr["stop"].round(2),
        "目标价": tr["target"].round(2),
        "股数": tr["shares"],
        "仓位$": (tr["shares"] * tr["entry"]).round(0),
        "出场时间": xt.dt.strftime("%H:%M"),
        "出场价": tr["exit"].round(2),
        "出场原因": tr["reason"].map(REASON).fillna(tr["reason"]),
        "毛盈亏$": (tr["pnl"] + tr["costs"]).round(2),
        "成本$": tr["costs"].round(2),
        "净盈亏$": tr["pnl"].round(2),
        "R": tr["r_multiple"].round(2),
    })
    log["账户余额$"] = (4000 + log["净盈亏$"].cumsum()).round(2)
    return log


def plot_equity(log: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(pd.to_datetime(log["日期"]), log["账户余额$"], lw=1.4, color="#2166ac", label="扣成本后")
    gross = 4000 + log["毛盈亏$"].cumsum()
    ax.plot(pd.to_datetime(log["日期"]), gross, lw=1.0, color="#999999", ls="--", label="扣成本前")
    ax.axhline(4000, color="k", lw=0.6)
    ax.set_title(title)
    ax.set_ylabel("账户 $")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_trade(row: pd.Series, path: Path):
    from gexlab.data import ibkr

    day = row["日期"]
    b = ibkr.load_bars(row["标的"], day, day)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(b))
    up = b["close"] >= b["open"]
    for i, (_, r) in enumerate(b.iterrows()):
        col = "#1a9850" if up.iloc[i] else "#d73027"
        ax.vlines(i, r["low"], r["high"], color=col, lw=0.8)
        ax.add_patch(plt.Rectangle((i - 0.35, min(r["open"], r["close"])), 0.7,
                                   max(abs(r["close"] - r["open"]), 1e-6), color=col))
    t = b.index.strftime("%H:%M")
    ei, xi = list(t).index(row["进场时间"]), list(t).index(row["出场时间"])
    ax.hlines(row["止损价"], ei, xi, colors="#d73027", ls="--", label=f"止损/参考线 {row['止损价']}")
    if pd.notna(row["目标价"]):
        ax.hlines(row["目标价"], ei, xi, colors="#1a9850", ls="--", label=f"目标 {row['目标价']}")
    up_trade = row["方向"].startswith("买入")
    ax.scatter([ei], [row["进场价"]], marker="^" if up_trade else "v", s=120, color="#2166ac", zorder=5,
               label=f"进场 {row['进场时间']} @ {row['进场价']}")
    ax.scatter([xi], [row["出场价"]], marker="x", s=120, color="k", zorder=5,
               label=f"出场 {row['出场时间']} @ {row['出场价']} ({row['出场原因']})")
    step = 6
    ax.set_xticks(x[::step])
    ax.set_xticklabels(t[::step], rotation=45)
    ax.set_title(f"#{row['编号']} {row['标的']} {day} {row['方向']}  净盈亏 ${row['净盈亏$']}  ({row['R']}R)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", choices=["neg_low20", "none"], default="neg_low20")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--gex-dir", default="data_cache/daily_gex")
    ap.add_argument("--plot", type=int, default=None, help="draw trade number N from the saved log")
    ap.add_argument("--no-stop", action="store_true", help="no stop loss: exit only at target or 15:55")
    ap.add_argument("--target-r", type=float, default=3.0)
    ap.add_argument("--min-pos", type=float, default=0.0, help="skip trades with position value below this $")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.filter + (f"_nostop_{a.target_r:g}R" if a.no_stop else "") + (f"_min{a.min_pos:g}" if a.min_pos else "")
    csv = OUT / f"trade_log_{tag}.csv"

    if a.plot is not None:
        log = pd.read_csv(csv, encoding="utf-8-sig", dtype={"进场时间": str, "出场时间": str})
        row = log[log["编号"] == a.plot].iloc[0]
        p = OUT / f"trade_{tag}_{a.plot}.png"
        plot_trade(row, p)
        print(f"chart: {p}")
        return

    log = build(a.filter, a.start, a.gex_dir, not a.no_stop, a.target_r, a.min_pos)
    log.to_csv(csv, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.unicode.east_asian_width", True)
    show = ["编号", "日期", "标的", "方向", "进场时间", "进场价", "止损价", "股数", "出场时间", "出场价",
            "出场原因", "净盈亏$", "R", "账户余额$"]
    print(f"\n前 15 笔：")
    print(log[show].head(15).to_string(index=False))
    print(f"\n最后 5 笔：")
    print(log[show].tail(5).to_string(index=False))
    m = log.assign(月=log["日期"].str[:7]).groupby("月").agg(
        笔数=("编号", "size"), 胜率=("净盈亏$", lambda x: f"{(x > 0).mean():.0%}"),
        毛盈亏=("毛盈亏$", "sum"), 成本=("成本$", "sum"), 净盈亏=("净盈亏$", "sum")).round(2)
    print("\n按月汇总：")
    print(m.to_string())
    print(f"\n合计 {len(log)} 笔，净盈亏 ${log['净盈亏$'].sum():.2f}，其中成本 ${log['成本$'].sum():.2f}；"
          f"出场原因 {log['出场原因'].value_counts().to_dict()}")
    plot_equity(log, OUT / f"equity_{tag}.png", f"策略 v1 现金账户回测（{tag}）")
    print(f"\n完整明细: {csv}\n资金曲线: {OUT / f'equity_{tag}.png'}")


if __name__ == "__main__":
    main()
