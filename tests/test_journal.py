import pandas as pd
import pytest

from gexlab import journal


def test_add_and_close_position(monkeypatch, tmp_path):
    monkeypatch.setattr(journal, "LIVE", tmp_path)
    monkeypatch.setattr(journal, "POS", tmp_path / "positions.csv")
    monkeypatch.setattr(journal, "CLOSED", tmp_path / "closed.csv")
    journal.add_position("nvda", "2026-12-07", 140.0, 9, "test")
    assert journal.held() == {"NVDA": pd.Timestamp("2026-12-07")}
    with pytest.raises(ValueError):
        journal.add_position("NVDA", "2026-12-08", 141.0, 1)
    row = journal.close_position("NVDA", "2026-12-10", 150.0, "close > SMA5")
    assert row["pnl"] < 90 and row["pnl"] > 85 and journal.positions().empty
    c = journal.closed()
    assert len(c) == 1 and c.iloc[0]["ret_pct"] == pytest.approx(7.14, abs=0.01)


def test_account_grows_with_pnl_and_respects_settlement(monkeypatch, tmp_path):
    monkeypatch.setattr(journal, "LIVE", tmp_path)
    monkeypatch.setattr(journal, "POS", tmp_path / "positions.csv")
    monkeypatch.setattr(journal, "CLOSED", tmp_path / "closed.csv")
    monkeypatch.setattr(journal, "SETTINGS", tmp_path / "settings.json")
    assert journal.account()["equity"] == 4000.0
    journal.set_capital(5000)
    journal.add_position("AAA", "2026-12-01", 100.0, 10)
    journal.close_position("AAA", "2026-12-07", 110.0)
    journal.add_position("BBB", "2026-12-07", 50.0, 20)
    a = journal.account(today="2026-12-07")
    assert 5090 < a["equity"] < 5100 and a["open_cost"] == 1000.0
    assert a["unsettled"] == 1100.0 and a["cash"] == pytest.approx(a["equity"] - 2100.0)
    assert journal.account(today="2026-12-08")["unsettled"] == 0.0
