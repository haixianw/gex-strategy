"""Live alert scanner: FVG after BOS on 5-minute bars, with GEX context. ALERTS ONLY, no orders.

Run during market hours with TWS (or IB Gateway) logged in, API enabled (Read-Only is fine):
  python scripts/live_scanner.py                    # live TWS port 7496, whole universe
  python scripts/live_scanner.py --port 7497        # paper TWS
  python scripts/live_scanner.py --symbols SPY QQQ NVDA
Run scripts/premarket_gex.py first each morning so the alerts can show GEX percentile and walls.

Each alert: printed in the terminal, shown as a macOS notification, and appended to
data_cache/live/signals_YYYYMMDD.csv. Fill in the columns `taken` (y/n), `reason`, and if
taken my_entry / my_exit / my_pnl. scripts/journal_review.py compares taken vs skipped later.
At 16:00 the day's bars are saved to data_cache/live/bars/ for that review.

Rules that stay fixed (not discretionary): always use a stop, stop trading after -1.5% on
the day, skip positions under ~$1,000 (leftover unsettled cash).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.live import LOG_COLS, evaluate_latest, gex_info_for_today  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data_cache" / "live"
NY = "America/New_York"


def notify(title: str, text: str):
    try:
        subprocess.run(["osascript", "-e", f'display notification "{text}" with title "{title}" sound name "Glass"'],
                       check=False, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def to_df(bars) -> pd.DataFrame:
    df = pd.DataFrame([{"time": b.date, "open": b.open, "high": b.high, "low": b.low, "close": b.close,
                        "volume": b.volume} for b in bars])
    if df.empty:
        return df
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_convert(NY)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--port", type=int, default=7496)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--client-id", type=int, default=21)
    ap.add_argument("--delayed", action="store_true", help="use delayed data if you have no real-time subscription")
    a = ap.parse_args()
    from ib_async import IB, Stock

    today = pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d")
    LIVE.mkdir(parents=True, exist_ok=True)
    log_f = LIVE / f"signals_{today.replace('-', '')}.csv"
    if not log_f.exists():
        pd.DataFrame(columns=LOG_COLS).to_csv(log_f, index=False, encoding="utf-8-sig")
    gex = {s: gex_info_for_today(ROOT / "data_cache" / "daily_gex" / f"{s}.csv", today) for s in a.symbols}
    missing = [s for s, g in gex.items() if not g]
    if missing:
        print(f"no GEX row for today (run premarket_gex.py first?): {' '.join(missing)}")

    ib = IB()
    ib.connect(a.host, a.port, clientId=a.client_id, readonly=True, timeout=20)
    if a.delayed:
        ib.reqMarketDataType(3)
    subs = {}
    seen = set()

    def on_update(bars, has_new_bar, sym):
        if not has_new_bar:
            return
        df = to_df(bars)
        if len(df) < 2:
            return
        done = df.iloc[:-1]  # the last bar is still forming
        done = done[done.index.date >= sorted(set(done.index.date))[-2:][0]]  # today + previous session
        alert = evaluate_latest(done, sym, gex.get(sym))
        if not alert:
            return
        key = (sym, alert["time"])
        if key in seen:
            return
        seen.add(key)
        pd.DataFrame([alert])[LOG_COLS].to_csv(log_f, mode="a", header=False, index=False, encoding="utf-8")
        g = gex.get(sym) or {}
        gex_txt = (f"GEX分位 {g.get('pct')} | PutWall {g.get('put_wall')} | CallWall {g.get('call_wall')}"
                   if g else "GEX: 无今日数据")
        side = "做多" if alert["side"] == "long" else f"做空(买{alert['how'].split()[1]})"
        msg = (f"{alert['time']} {sym} {side}  限价 {alert['limit']}  止损 {alert['stop']}  "
               f"目标 {alert['target_3R']}  缺口/ATR {alert['gap_atr']}")
        print("\n" + "=" * 100 + f"\n{msg}\n{gex_txt}\n" + "=" * 100, flush=True)
        notify(f"{sym} {side}", f"限价 {alert['limit']} 止损 {alert['stop']} 目标 {alert['target_3R']}")

    for s in a.symbols:
        c = Stock(s, "SMART", "USD")
        if not ib.qualifyContracts(c):
            print(f"skip {s}: contract not found")
            continue
        bars = ib.reqHistoricalData(c, "", "2 D", "5 mins", "TRADES", useRTH=True, formatDate=2,
                                    keepUpToDate=True)
        bars.updateEvent += lambda b, new, s=s: on_update(b, new, s)
        subs[s] = bars
        ib.sleep(0.2)
    print(f"watching {len(subs)} symbols; alerts go to {log_f}. Ctrl+C to stop.")

    try:
        while True:
            ib.sleep(5)
            now = pd.Timestamp.now(tz=NY)
            if now.strftime("%H:%M") >= "16:01":
                break
    except KeyboardInterrupt:
        pass
    finally:
        out = LIVE / "bars"
        out.mkdir(parents=True, exist_ok=True)
        for s, bars in subs.items():
            df = to_df(bars)
            df = df[df.index.strftime("%Y-%m-%d") == today]
            if len(df):
                df.rename_axis("time").to_csv(out / f"{s}_{today}.csv")
        ib.disconnect()
        print(f"saved today's bars to {out}")


if __name__ == "__main__":
    main()
