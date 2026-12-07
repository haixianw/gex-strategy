"""Symbols of the swing strategy (99): 9 ETFs + 40 'hot' stocks + 50 older large caps.

The GEX + trend ranking was validated on ALL of them together (2024-01..2026-12), so ALL is the
default everywhere. HOT was picked on 2026-12-04 (survivorship bias: today's winners);
BROAD (2026-12-06) are large caps that were big before 2024, incl. several that did badly since.
"""
ETFS = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLF", "XLE", "TLT", "GLD"]
HOT = [
    "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AMD", "AVGO", "NFLX", "PLTR", "MU", "COIN",
    "ORCL", "CRM", "ADBE", "INTC", "ARM", "SMCI", "QCOM", "MRVL",
    "MSTR", "HOOD", "SOFI", "UBER", "SHOP", "SNOW", "RBLX", "RIVN",
    "JPM", "BAC", "LLY", "UNH", "BA", "DIS", "WMT", "XOM",
    "LITE", "IONQ", "QNT",
]
BROAD = [
    "KO", "PEP", "PG", "JNJ", "MRK", "PFE", "ABBV", "ABT", "TMO", "AMGN", "GILD", "BMY", "CVS", "MDT",
    "HD", "LOW", "MCD", "SBUX", "NKE", "TGT", "COST",
    "CAT", "DE", "HON", "GE", "MMM", "UPS", "FDX", "LMT", "RTX",
    "CVX", "COP", "T", "VZ", "CMCSA", "CSCO", "IBM", "TXN",
    "V", "MA", "PYPL", "GS", "MS", "C", "WFC", "AXP", "SCHW", "F", "GM", "BLK",
]
ALL = ETFS + HOT + BROAD
UNIVERSE = ETFS + HOT  # the original 49 (kept for old commands)


def group_of(symbol: str) -> str:
    return "ETF" if symbol in ETFS else ("broad stock" if symbol in BROAD else "hot stock")
