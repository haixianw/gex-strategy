"""GEX percentile: compare each symbol's Net GEX with its OWN history (no look-ahead)."""
from __future__ import annotations

import pandas as pd


def trailing_percentile(x: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Percentile (0..1) of today's value within the previous `window` days INCLUDING today.
    Uses only data up to and including the current day."""
    return x.rolling(window, min_periods=min_periods).apply(lambda w: (w <= w[-1]).mean(), raw=True)
