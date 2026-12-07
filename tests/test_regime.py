import numpy as np
import pandas as pd

from gexlab.regime import trailing_percentile


def test_trailing_percentile_no_lookahead():
    x = pd.Series(np.arange(100.0))
    p = trailing_percentile(x, window=50, min_periods=10)
    assert np.isnan(p.iloc[5]) and p.iloc[60] == 1.0
    y = x.copy()
    y.iloc[80:] = -1000  # future change must not affect earlier values
    assert trailing_percentile(y, 50, 10).iloc[:80].equals(p.iloc[:80])
