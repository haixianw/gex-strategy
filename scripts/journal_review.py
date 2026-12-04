"""Review the live journal: did your discretion (taken vs skipped) beat the mechanical rule?

Reads every data_cache/live/signals_*.csv the scanner wrote (with your `taken` y/n and
`reason` filled in), scores each signal with the v1 rules on that day's saved bars
(data_cache/live/bars/), and compares:
  - all signals (= the mechanical strategy)
  - signals you took   vs   signals you skipped
  - your actual P&L on taken trades (my_pnl), if filled
Usage:  python scripts/journal_review.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.live import score_signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data_cache" / "live"
NY = "America/New_York"


def main():
    files = sorted(LIVE.glob("signals_*.csv"))
    if not files:
        print("no journal files yet")
        return
    j = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype={"time": str, "taken": str}) for f in files],
                  ignore_index=True)
    rows = []
    for _, r in j.iterrows():
        f = LIVE / "bars" / f"{r['symbol']}_{r['date']}.csv"
        if not f.exists():
            rows.append({"filled": None, "rule_R": None, "rule_gross_R": None, "rule_exit": "no bars saved"})
            continue
        b = pd.read_csv(f)
        b.index = pd.to_datetime(b.pop("time"), utc=True).dt.tz_convert(NY)
        rows.append(score_signal(b, r))
    j = pd.concat([j, pd.DataFrame(rows)], axis=1)
    j["taken"] = j["taken"].fillna("").str.strip().str.lower().map(
        {"y": "taken", "yes": "taken", "1": "taken", "是": "taken", "n": "skipped", "no": "skipped",
         "0": "skipped", "否": "skipped"}).fillna("not marked")
    j.to_csv(LIVE / "journal_scored.csv", index=False, encoding="utf-8-sig")

    def summ(x):
        x = x[x["filled"] == True]  # noqa: E712
        return pd.Series({"signals_filled": len(x), "win%": round((x["rule_R"] > 0).mean() * 100, 1) if len(x) else None,
                          "avg_R_after_costs": round(x["rule_R"].mean(), 3) if len(x) else None,
                          "sum_R": round(x["rule_R"].sum(), 1)})

    pd.set_option("display.width", 200)
    print(f"{len(j)} signals over {j['date'].nunique()} days\n")
    print("Mechanical rule outcome (v1 exits), by your decision:")
    print(pd.concat({"ALL signals": summ(j), **{k: summ(g) for k, g in j.groupby("taken")}}, axis=1).T.to_string())
    pnl = pd.to_numeric(j.loc[j["taken"] == "taken", "my_pnl"], errors="coerce").dropna()
    if len(pnl):
        print(f"\nYour actual P&L on taken trades: {len(pnl)} trades, total ${pnl.sum():.2f}, "
              f"win rate {(pnl > 0).mean():.0%}, avg ${pnl.mean():.2f}")
    if j["reason"].notna().any():
        print("\nBy your reason (taken trades):")
        t = j[(j["taken"] == "taken") & j["reason"].notna()]
        if len(t):
            print(t.groupby("reason").apply(summ, include_groups=False).to_string())
    print(f"\nfull table: {LIVE / 'journal_scored.csv'}")
    print("Needs a few dozen signals in each group before the difference means anything.")


if __name__ == "__main__":
    main()
