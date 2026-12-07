"""Check that TWS accepts the strategy's order types through the API WITHOUT sending anything.

Uses IBKR "what-if" orders: TWS validates the order and returns commission/margin, but nothing is placed.
    python scripts/ib_selftest.py            # live account, port 7496
    python scripts/ib_selftest.py --paper    # paper account, port 7497
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gexlab import broker, store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--symbol", default="F")
    a = ap.parse_args()
    port = broker.PAPER if a.paper else broker.LIVE
    from ib_async import OrderState, Stock

    ib = broker.connect(port)
    errors = []
    ib.errorEvent += lambda reqId, code, msg, *rest: errors.append(f"{code}: {msg}")
    try:
        st = broker.account_state(ib)
        print(f"connected: port {port}, client id {ib.client.clientId}, account {st['account']}")
        print(f"  settled cash ${st['settled_cash'] or 0:,.2f}; stock positions {len(st['positions'])}; "
              f"open strategy orders {sorted(st['open_tagged']) or 'none'}; unsynced fills {sorted(st['unsynced']) or 'none'}")
        c = Stock(a.symbol, "SMART", "USD")
        if not ib.qualifyContracts(c):
            print(f"FAIL: IBKR does not know {a.symbol}")
            return
        d = store.load_daily(a.symbol)
        close = float(d["close"].iloc[-1]) if len(d) else 10.0
        held = sorted(k for k, v in st["positions"].items() if v >= 1)
        sc = Stock(held[0], "SMART", "USD") if held else c  # sells are tested on a stock you hold (cash account)
        if held:
            ib.qualifyContracts(sc)
        tests = {
            "BUY 1 LOO (opening limit)": (c, {"type": "LOO", "qty": 1, "limit": round(close * 1.02, 2)}),
            "SELL 1 MOO (opening market)": (sc, {"type": "MOO", "qty": 1, "limit": None}),
            "SELL 1 MOC (closing market)": (sc, {"type": "MOC", "qty": 1, "limit": None}),
        }
        ok_all = True
        for name, (con, r) in tests.items():
            errors.clear()
            s = ib.whatIfOrder(con, broker._order(r))
            ib.sleep(1)
            comm = getattr(s, "commissionAndFees", None) if s else None
            good = s is not None and s != OrderState()  # empty state = TWS refused or did not answer
            msg = "; ".join(e for e in errors if not e.startswith(("2104", "2106", "2158", "2107", "2108")))
            if msg or not good:
                ok_all = False
                print(f"FAIL  {name} {con.symbol}: {msg or 'no answer from TWS'}")
            else:
                c_txt = f"commission ~${comm:.2f}" if comm is not None and comm < 1e9 else "accepted"
                print(f"OK    {name} {con.symbol}: {c_txt}")
        print("\nNothing was sent (what-if only)." + ("  All order types accepted." if ok_all else
              "  Some checks failed: paste this output."))
        print("Note: a SELL what-if for a stock you do not hold may be refused in a cash account; that is expected.")
    finally:
        ib.disconnect()


if __name__ == "__main__":
    main()
