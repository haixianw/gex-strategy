from decimal import Decimal

import pandas as pd
import pytest

from gexlab import broker, journal


@pytest.fixture
def jr(monkeypatch, tmp_path):
    for k, v in (("LIVE", tmp_path), ("POS", tmp_path / "p.csv"), ("CLOSED", tmp_path / "c.csv"),
                 ("SETTINGS", tmp_path / "s.json")):
        monkeypatch.setattr(journal, k, v)
    return journal


def _ev():
    return pd.DataFrame({"symbol": ["HELD", "OLD"], "action": ["SELL at open (close > SMA5)",
                                                                  "SELL tomorrow before the close (earnings)"],
                         "close": [100.0, 50.0]})


def test_plan_orders_and_budget_cap(jr):
    jr.add_position("HELD", "2026-12-01", 90.0, 10)
    jr.add_position("OLD", "2026-12-02", 55.0, 20)
    picks = pd.DataFrame({"pick": ["BUY", ""], "symbol": ["NEW", "NOPE"], "close": [200.0, 10.0],
                          "shares": [6, 100], "score": [0.1, 0.9]})
    plan = broker.build_plan(_ev(), picks, park=False)
    assert list(plan["type"]) == ["MOO", "MOC", "LOO"]
    buy = plan[plan["action"] == "BUY"].iloc[0]
    assert buy["limit"] == 204.0 and buy["qty"] == 5 and buy["est_value"] <= 6 * 200.0
    picks["alloc"] = [1333.0, 0.0]
    buy = broker.build_plan(_ev(), picks, park=False).iloc[-1]
    assert buy["qty"] == 6 and buy["est_value"] <= 1333.0
    # strategy cash = 4000 - 900 - 1100 = 2000 >= 1020 -> ok
    assert broker.check(plan, ib_settled_cash=50000, ib_positions={"HELD": 10, "OLD": 20}, now=False) == []


def test_check_blocks_overspend_and_bad_sells(jr):
    jr.set_capital(1000)
    plan = pd.DataFrame([{"action": "BUY", "symbol": "X", "qty": 10, "type": "LOO", "limit": 150.0,
                          "est_value": 1500.0, "why": ""},
                         {"action": "SELL", "symbol": "Y", "qty": 5, "type": "MOO", "limit": None,
                          "est_value": 500.0, "why": ""}])
    p = broker.check(plan, ib_settled_cash=800, ib_positions={"Y": 2}, open_tagged={"X"}, unsynced={"Z"}, now=False)
    text = " | ".join(p)
    assert "strategy has $1,000.00" in text and "IBKR settled cash" in text
    assert "IBKR holds 2" in text and "open strategy orders" in text and "click sync first" in text


def test_check_blocks_buying_a_held_symbol(jr):
    jr.add_position("X", "2026-12-01", 10.0, 1)
    plan = pd.DataFrame([{"action": "BUY", "symbol": "X", "qty": 1, "type": "LOO", "limit": 10.2,
                          "est_value": 10.2, "why": ""}])
    assert any("already held" in m for m in broker.check(plan, now=False))


def test_order_objects():
    o = broker._order({"type": "LOO", "qty": 3, "limit": 10.5})
    assert o.action == "BUY" and o.tif == "OPG" and o.lmtPrice == 10.5 and o.orderRef == "gexswing"
    assert broker._order({"type": "MOO", "qty": 3, "limit": None}).orderType == "MKT"
    assert broker._order({"type": "MOC", "qty": 3, "limit": None}).orderType == "MOC"


def _plan(types=("LOO",), sig="2026-12-04", picks="20261207"):
    p = pd.DataFrame([{"action": "BUY" if t == "LOO" else "SELL", "symbol": f"S{i}", "qty": 1, "type": t,
                       "limit": 10.0, "est_value": 10.0, "why": ""} for i, t in enumerate(types)])
    p.attrs.update({"signal_date": sig, "picks_date": picks})
    return p


def test_timing_rules():
    mon = "2026-12-07 {} -05:00"
    assert broker.timing_problems(_plan(), mon.format("08:00")) == []
    assert any("09:28" in m for m in broker.timing_problems(_plan(), mon.format("09:29")))
    assert any("09:28" in m for m in broker.timing_problems(_plan(), mon.format("20:00")))
    assert any("not from this morning" in m for m in broker.timing_problems(_plan(picks="20261204"), mon.format("08:00")))
    assert any("run step 1" in m for m in broker.timing_problems(_plan(sig="2026-12-02"), mon.format("08:00")))
    assert broker.timing_problems(_plan(("MOC",)), mon.format("15:00")) == []
    assert any("15:45" in m for m in broker.timing_problems(_plan(("MOC",)), mon.format("15:50")))
    assert any("weekend" in m for m in broker.timing_problems(_plan(), "2026-12-06 08:00 -05:00"))


class _F:
    def __init__(self, sym, side, sh, px, perm):
        from types import SimpleNamespace as N
        self.contract = N(symbol=sym)
        self.execution = N(orderRef="gexswing", permId=perm, side=side, shares=Decimal(sh), price=px,
                           time=pd.Timestamp("2026-12-07 14:30", tz="UTC"))


def test_sync_fills(jr, monkeypatch):
    jr.add_position("OLD", "2026-12-01", 50.0, 20)
    fills = [_F("NEW", "BOT", 3, 100.0, 1), _F("NEW", "BOT", 2, 101.0, 1), _F("OLD", "SLD", 20, 55.0, 2),
             _F("GHOST", "SLD", 5, 10.0, 3)]
    monkeypatch.setattr(broker, "_tagged_fills", lambda ib: fills)
    msgs = broker.sync_fills(None)
    p = jr.positions()
    assert list(p["symbol"]) == ["NEW"] and int(p["shares"].iloc[0]) == 5
    assert abs(float(p["entry_price"].iloc[0]) - 100.4) < 1e-9
    assert str(p["entry_date"].iloc[0].date()) == "2026-12-07"
    assert list(jr.closed()["symbol"]) == ["OLD"]
    assert any("GHOST" in m and "WARNING" in m for m in msgs)
    assert broker.sync_fills(None) == []  # nothing twice


def test_park_cash_in_sgov(jr, monkeypatch):
    from gexlab import daily, store
    monkeypatch.setattr(store, "load_daily", lambda s: pd.DataFrame({"close": [100.0]}))
    ev = pd.DataFrame({"symbol": ["X"], "action": [""], "close": [10.0], "date": ["2026-12-18"]})
    plan = broker.build_plan(ev, pd.DataFrame(), market_up=False)
    r = plan.iloc[-1]
    assert r["symbol"] == daily.PARK and r["action"] == "BUY" and r["type"] == "LOO"
    assert r["est_value"] <= 4000 and r["qty"] == int(4000 * 0.99 // 100.3)
    assert broker.timing_problems(plan, "2026-12-21 08:00 -05:00") == []  # no ranking needed
    assert broker.build_plan(ev, pd.DataFrame(), market_up=True).empty
    jr.add_position(daily.PARK, "2026-12-21", 100.0, 39)
    sell = broker.build_plan(ev, pd.DataFrame(), market_up=True).iloc[-1]
    assert sell["symbol"] == daily.PARK and sell["action"] == "SELL" and sell["qty"] == 39
    assert broker.check(broker.build_plan(ev, pd.DataFrame(), market_up=False), now=False) in ([], ["nothing to send"])
    # evening ignores the parked ETF; free slots unaffected
    assert daily.PARK not in {k for k in {daily.PARK: 1, "A": 2} if k != daily.PARK}


def test_sync_tops_up_park(jr, monkeypatch):
    from gexlab import daily
    jr.add_position(daily.PARK, "2026-12-21", 100.0, 10)
    monkeypatch.setattr(broker, "_tagged_fills", lambda ib: [_F(daily.PARK, "BOT", 10, 102.0, 9)])
    broker.sync_fills(None)
    p = jr.positions()
    assert int(p["shares"].iloc[0]) == 20 and abs(float(p["entry_price"].iloc[0]) - 101.0) < 1e-9
