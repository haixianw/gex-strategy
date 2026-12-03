"""Draw one session with FVG zones and the backtest's FVG trades.

Usage: python scripts/plot_fvg.py SPY 2026-11-30 [--out chart.png]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.backtest import BacktestConfig, run  # noqa: E402
from gexlab.data import yahoo  # noqa: E402
from gexlab.fvg import find_fvgs, fvg_signals  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
UP, DN, BLUE = "#1a9850", "#d73027", "#2166ac"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", default="SPY")
    ap.add_argument("date")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    allbars = yahoo.fetch_bars(a.symbol, "5m", "60d")
    day = allbars[allbars.index.strftime("%Y-%m-%d") == a.date]
    pos = {t: i for i, t in enumerate(day.index)}
    o, h, l, c = (day[k].to_numpy() for k in ("open", "high", "low", "close"))
    gaps = find_fvgs(day)
    trades, _ = run(day, BacktestConfig(), signals=fvg_signals(day))

    fig, ax = plt.subplots(figsize=(15, 7.5), dpi=130)
    for t, g in gaps.iterrows():
        i = pos[t]
        col = UP if g.dir == 1 else DN
        ax.add_patch(plt.Rectangle((i - 2.4, g.bottom), 14.4, g.top - g.bottom, color=col, alpha=0.18, lw=0))
        ax.annotate("", (i - 2, g.top if g.dir == 1 else g.bottom), (i - 2, g.bottom if g.dir == 1 else g.top))
        ax.text(i - 2.3, g.top if g.dir == 1 else g.bottom, "FVG↑" if g.dir == 1 else "FVG↓", fontsize=7.5,
                color=col, va="bottom" if g.dir == 1 else "top", fontweight="bold")
    for i in range(len(day)):
        col = UP if c[i] >= o[i] else DN
        ax.vlines(i, l[i], h[i], color=col, lw=1)
        ax.add_patch(plt.Rectangle((i - 0.3, min(o[i], c[i])), 0.6, max(abs(c[i] - o[i]), 0.01), color=col))
    for t in trades.itertuples():
        i, j = pos[t.entry_time], pos[t.exit_time]
        ax.plot(i, t.entry, "o", color=BLUE, ms=8, zorder=5)
        ax.hlines(t.stop, i, j, colors=BLUE, linestyles=":", lw=1.3)
        if t.target:
            ax.hlines(t.target, i, j, colors=BLUE, linestyles="-.", lw=1.3)
        ax.plot(j, t.exit, "X", color="black", ms=9, zorder=5)
        res = {"target": "止盈", "stop": "止损", "eod": "收盘平仓", "end": "未平"}.get(t.reason, t.reason)
        side = "买入" if t.dir == 1 else "卖空"
        ax.annotate(f"回踩{side} {t.entry:.2f}\n止损 {t.stop:.2f}\n{res} {t.exit:.2f}（{t.r_multiple:+.1f}R）",
                    (i, t.entry), (i + 1.5, t.entry + (h.max() - l.min()) * (0.12 if t.dir == 1 else -0.14)),
                    fontsize=8.5, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, alpha=0.9))
    ticks = [i for i in range(len(day)) if day.index[i].minute in (0, 30)]
    ax.set_xticks(ticks, [day.index[i].strftime("%H:%M") for i in ticks])
    ax.set_xlim(-1, len(day) + 2)
    ax.set_title(f"{a.symbol} 5 分钟 {a.date}：FVG（三根同色 K 线，第 1 根与第 3 根之间的缺口）回踩进场", fontsize=13)
    ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=UP, alpha=0.3, label="看涨 FVG：第 1 根最高价 ~ 第 3 根最低价"),
        plt.Rectangle((0, 0), 1, 1, color=DN, alpha=0.3, label="看跌 FVG：第 3 根最高价 ~ 第 1 根最低价"),
        Line2D([], [], marker="o", color=BLUE, ls="", label="回踩到缺口上沿时限价进场"),
        Line2D([], [], color=BLUE, ls=":", label="止损：第 1 根 K 线的最低（最高）价"),
        Line2D([], [], color=BLUE, ls="-.", label="目标：2 倍风险"),
        Line2D([], [], marker="X", color="black", ls="", label="出场"),
    ], loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    path = a.out or f"fvg_{a.symbol}_{a.date}.png"
    fig.savefig(path)
    print(path)


if __name__ == "__main__":
    main()
