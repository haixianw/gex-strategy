"""Draw one session's 5m candles with swing points, BOS / CHOCH breaks and an example entry.

Usage: python scripts/plot_structure.py SPY 2026-11-25 [--out chart.png]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import yahoo  # noqa: E402
from gexlab.structure import detect_structure, find_swings  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

UP, DN, GREY = "#1a9850", "#d73027", "#555555"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", default="SPY")
    ap.add_argument("date")
    ap.add_argument("--left", type=int, default=3)
    ap.add_argument("--right", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    bars = yahoo.fetch_bars(a.symbol, "5m", "60d")
    day = bars[bars.index.strftime("%Y-%m-%d") == a.date]
    out = detect_structure(day, a.left, a.right, reset_daily=False)
    sw = find_swings(day, a.left, a.right)
    x = np.arange(len(day))
    o, h, l, c = (day[k].to_numpy() for k in ("open", "high", "low", "close"))

    fig, ax = plt.subplots(figsize=(15, 7.5), dpi=130)
    # trend background
    tr = out["trend"].to_numpy()
    for i in range(len(x)):
        if tr[i]:
            ax.axvspan(i - 0.5, i + 0.5, color=UP if tr[i] > 0 else DN, alpha=0.06, lw=0)
    # candles
    for i in x:
        col = UP if c[i] >= o[i] else DN
        ax.vlines(i, l[i], h[i], color=col, lw=1)
        ax.add_patch(plt.Rectangle((i - 0.3, min(o[i], c[i])), 0.6, max(abs(c[i] - o[i]), 0.01), color=col))
    # swings
    span = h.max() - l.min()
    for s in sw.itertuples():
        if s.kind == "H":
            ax.plot(s.bar, s.price + span * 0.015, "v", color=DN, ms=7)
        else:
            ax.plot(s.bar, s.price - span * 0.015, "^", color=UP, ms=7)
    # breaks
    first_entry_done = False
    for i, (ev, lvl) in enumerate(zip(out["event"], out["level"])):
        if not ev:
            continue
        kind = "H" if ev.endswith("UP") else "L"
        src = sw[(sw.kind == kind) & (np.isclose(sw.price, lvl)) & (sw.bar < i)]
        j = int(src.bar.iloc[-1]) if len(src) else i - 5
        col = UP if ev.endswith("UP") else DN
        ax.hlines(lvl, j, i, colors=col, linestyles="--", lw=1.4)
        name = ev.replace("_UP", " ↑").replace("_DN", " ↓")
        dy = span * (0.07 if ev.endswith("UP") else -0.09)
        ax.annotate(f"{name}\n{day.index[i]:%H:%M} 收盘突破 {lvl:.2f}", (i, c[i]), (i, lvl + dy),
                    ha="center", fontsize=9, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1))
        if not first_entry_done and ev == "BOS_UP" and i + 1 < len(day):
            stop = out["last_swing_low"].iloc[i]
            entry = o[i + 1]
            ax.plot(i + 1, entry, marker="o", color="#2166ac", ms=8, zorder=5)
            ax.hlines(stop, i + 1, min(i + 15, len(day) - 1), colors="#2166ac", lw=1.2, linestyles=":")
            tgt = entry + 2 * (entry - stop)
            ax.hlines(tgt, i + 1, min(i + 15, len(day) - 1), colors="#2166ac", lw=1.2, linestyles="-.")
            ax.text(min(i + 15, len(day) - 1) + 0.3, stop, f"止损 {stop:.2f}（最近摆动低点）", color="#2166ac", fontsize=8.5, va="center")
            ax.text(min(i + 15, len(day) - 1) + 0.3, tgt, f"2R 目标 {tgt:.2f}", color="#2166ac", fontsize=8.5, va="center")
            ax.text(i + 1.4, entry, f"下一根开盘进场 {entry:.2f}", color="#2166ac", fontsize=8.5, va="top")
            first_entry_done = True

    ticks = [i for i in x if day.index[i].minute in (0, 30)]
    ax.set_xticks(ticks, [day.index[i].strftime("%H:%M") for i in ticks])
    ax.set_xlim(-1, len(x) + 8)
    ax.set_title(f"{a.symbol} 5 分钟 K 线 {a.date}：摆动点 / BOS / CHOCH（左右各 {a.left} 根确认，收盘价突破）", fontsize=13)
    ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    legend = [Line2D([], [], marker="v", color=DN, ls="", label="摆动高点（右侧 3 根走完才确认）"),
              Line2D([], [], marker="^", color=UP, ls="", label="摆动低点"),
              Line2D([], [], color=UP, ls="--", label="向上突破的摆动高点"),
              Line2D([], [], color=DN, ls="--", label="向下跌破的摆动低点"),
              plt.Rectangle((0, 0), 1, 1, color=UP, alpha=0.15, label="背景：当前趋势（绿=多 / 红=空）")]
    ax.legend(handles=legend, loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    path = a.out or f"structure_{a.symbol}_{a.date}.png"
    fig.savefig(path)
    print(path)


if __name__ == "__main__":
    main()
