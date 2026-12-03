import numpy as np
import pandas as pd
from gexlab.structure import find_swings, detect_structure


def bars_from_closes(closes):
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c})


def test_swing_confirmed_late():
    b = bars_from_closes([1, 2, 3, 5, 3, 2, 1, 1])
    sw = find_swings(b, left=2, right=2)
    hi = sw[sw.kind == "H"].iloc[0]
    assert hi.bar == 3 and hi.confirmed_at == 5


def test_bos_then_choch():
    # up-swing high at 5, pullback, break above 5 -> BOS_UP;
    # then swing low forms, price collapses below it -> CHOCH_DN
    closes = [1, 2, 3, 5, 4, 3, 2.5, 3, 4, 6, 7, 6, 5.5, 6.5, 7.5, 6, 5, 4, 3]
    out = detect_structure(bars_from_closes(closes), left=2, right=2, reset_daily=False)
    ev = [e for e in out["event"] if e]
    assert ev[0] == "BOS_UP"
    assert "CHOCH_DN" in ev


def test_no_lookahead():
    closes = list(np.sin(np.linspace(0, 12, 120)) * 5 + 100)
    full = detect_structure(bars_from_closes(closes), 3, 3, reset_daily=False)
    for cut in (40, 70, 100):
        part = detect_structure(bars_from_closes(closes[:cut]), 3, 3, reset_daily=False)
        assert list(part["event"]) == list(full["event"].iloc[:cut])
