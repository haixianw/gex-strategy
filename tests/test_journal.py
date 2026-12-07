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
