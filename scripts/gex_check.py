"""Sanity check of the open Net GEX for one symbol and day (Theta Terminal running).

  python scripts/gex_check.py AAPL
  python scripts/gex_check.py AAPL 20261204

Prints: rows and duplicate contracts in each ThetaData table, how much open interest found an IV
(merge coverage), IV range, call vs put GEX, Net GEX under three sign assumptions, Gamma Flip,
walls, the strikes with the most GEX, and how much comes from the nearest expiries.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab import gex  # noqa: E402
from gexlab.data import thetadata as td  # noqa: E402

KEYS = ["expiration", "strike", "right"]


def main():
    sym = sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL"
    date = sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.now(tz="America/New_York").strftime("%Y%m%d")
    prev = None
    for k in range(1, 6):
        p = (pd.Timestamp(date) - pd.offsets.BDay(k)).strftime("%Y%m%d")
        if not td.eod_greeks(sym, p).empty:
            prev = p
            break
    oi, eg = td.open_interest(sym, date), td.eod_greeks(sym, prev) if prev else pd.DataFrame()
    if oi.empty or eg.empty:
        print(f"no data: OI rows {len(oi)}, EOD greeks rows {len(eg)} (prev session {prev})")
        return
    print(f"{sym}: OI of {date} ({len(oi)} rows, {oi.duplicated(KEYS).sum()} duplicate contracts), "
          f"IV from close {prev} ({len(eg)} rows, {eg.duplicated(KEYS).sum()} duplicate contracts)")
    print("right values:", sorted(oi["right"].unique()), "/", sorted(eg["right"].unique()),
          "| strike sample:", list(oi["strike"].head(3)))
    m = eg[KEYS + ["implied_vol", "underlying_price"]].merge(oi[KEYS + ["open_interest"]], on=KEYS)
    print(f"merge: {len(m)} contracts, covers {m['open_interest'].sum() / oi['open_interest'].sum():.0%} of total OI; "
          f"IV>0 on {(m['implied_vol'] > 0).mean():.0%}, IV median {m.loc[m['implied_vol'] > 0, 'implied_vol'].median():.2f}")
    spot = float(eg["underlying_price"].median())
    chain = pd.DataFrame({"expiry": pd.to_datetime(m["expiration"]), "strike": m["strike"].astype(float),
                          "right": m["right"].str.upper().str[0], "oi": m["open_interest"], "iv": m["implied_vol"]})
    asof = pd.Timestamp(date).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
    s, by, _ = gex.compute(chain, spot, asof)
    calls = chain["right"] == "C"
    print(f"\nspot {spot:.2f} | call OI {chain.loc[calls, 'oi'].sum():,.0f} vs put OI {chain.loc[~calls, 'oi'].sum():,.0f}")
    print(f"call GEX {s.call_gex / 1e9:+.3f}B  put GEX {s.put_gex / 1e9:+.3f}B  -> Net {s.net_gex / 1e9:+.3f}B "
          f"(per 1% move, dealers long calls / short puts)")
    for model, lab in (("all_short", "dealers short everything"),
                       (lambda c: -gex._signs(c, "call_pos_put_neg"), "dealers short calls / long puts")):
        alt, _, _ = gex.compute(chain, spot, asof, sign_model=model)
        print(f"   other assumption, {lab}: Net {alt.net_gex / 1e9:+.3f}B")
    print(f"Gamma Flip {s.gamma_flip}  Call Wall {s.call_wall}  Put Wall {s.put_wall}  ({s.n_contracts} contracts used)")
    by["abs"] = by["net_gex"].abs()
    print("\nstrikes with the most GEX ($M):")
    print((by.sort_values("abs", ascending=False).head(8)[["strike", "call_gex", "put_gex", "net_gex"]]
           .set_index("strike") / 1e6).round(1).to_string())
    df = gex.prepare_chain(chain, spot, asof)
    df["gex"] = gex.contract_gex(df, spot)
    share = df.groupby("expiry")["gex"].apply(lambda x: x.abs().sum())
    share = (share / share.sum() * 100).round(1).head(6)
    print("\nshare of |GEX| by expiry (nearest 6):")
    print(share.to_string())


if __name__ == "__main__":
    main()
