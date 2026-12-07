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
    plan = broker.build_plan(_ev(), picks)
    assert list(plan["type"]) == ["MOO", "MOC", "LOO"]
    buy = plan[plan["action"] == "BUY"].iloc[0]
    assert buy["limit"] == 204.0 and buy["qty"] == 5 and buy["est_value"] <= 6 * 200.0
    picks["alloc"] = [1333.0, 0.0]
    buy = broker.build_plan(_ev(), picks).iloc[-1]
    assert buy["qty"] == 6 and buy["est_value"] <= 1333.0
    # strategy cash = 4000 - 900 - 1100 = 2000 >= 1020 -> ok
    assert broker.check(plan, ib_settled_cash=50000, ib_positions={"HELD": 10, "OLD": 20}) == []


def test_check_blocks_overspend_and_bad_sells(jr):
    jr.set_capital(1000)
    plan = pd.DataFrame([{"action": "BUY", "symbol": "X", "qty": 10, "type": "LOO", "limit": 150.0,
                          "est_value": 1500.0, "why": ""},
                         {"action": "SELL", "symbol": "Y", "qty": 5, "type": "MOO", "limit": None,
                          "est_value": 500.0, "why": ""}])
    p = broker.check(plan, ib_settled_cash=800, ib_positions={"Y": 2}, open_tagged={"X"})
    text = " | ".join(p)
    assert "strategy has $1,000.00" in text and "IBKR settled cash" in text
    assert "IBKR holds 2" in text and "open strategy orders" in text


def test_check_blocks_buying_a_held_symbol(jr):
    jr.add_position("X", "2026-12-01", 10.0, 1)
    plan = pd.DataFrame([{"action": "BUY", "symbol": "X", "qty": 1, "type": "LOO", "limit": 10.2,
                          "est_value": 10.2, "why": ""}])
    assert any("already held" in m for m in broker.check(plan))


def test_order_objects():
    o = broker._order({"type": "LOO", "qty": 3, "limit": 10.5})
    assert o.action == "BUY" and o.tif == "OPG" and o.lmtPrice == 10.5 and o.orderRef == "gexswing"
    assert broker._order({"type": "MOO", "qty": 3, "limit": None}).orderType == "MKT"
    assert broker._order({"type": "MOC", "qty": 3, "limit": None}).orderType == "MOC"
