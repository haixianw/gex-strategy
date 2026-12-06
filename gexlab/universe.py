"""Trading universe: liquid ETFs + stocks with very active options.

CORE16 is the original research universe (2026-12-03). ADDED are the symbols agreed on
2026-12-04 to widen the scanner. UNIVERSE (the default everywhere) = CORE16 + ADDED.
"""
CORE16 = ["SPY", "QQQ", "IWM", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL",
          "AMD", "AVGO", "NFLX", "PLTR", "MU", "COIN"]
ADDED = [
    "DIA", "SMH", "XLF", "XLE", "TLT", "GLD",                         # ETFs
    "ORCL", "CRM", "ADBE", "INTC", "ARM", "SMCI", "QCOM", "MRVL",     # tech / semis
    "MSTR", "HOOD", "SOFI", "UBER", "SHOP", "SNOW", "RBLX", "RIVN",   # growth
    "JPM", "BAC", "LLY", "UNH", "BA", "DIS", "WMT", "XOM",            # other large caps
    "LITE", "IONQ", "QNT",                                            # requested by the person (QNT = Quantinuum, IPO 2026)
]
UNIVERSE = CORE16 + ADDED

# BROAD (2026-12-06): 50 large, mostly "boring" S&P 100 companies that were big BEFORE 2024,
# including several that did badly since (PFE, CVS, NKE, UPS, TGT, PYPL, MMM, F ...).
# Used to check that the swing rule is not just an artefact of picking today's winners.
# Research only (swing_study / swing_signals --broad); not added to the intraday scanner.
BROAD = [
    "KO", "PEP", "PG", "JNJ", "MRK", "PFE", "ABBV", "ABT", "TMO", "AMGN", "GILD", "BMY", "CVS", "MDT",
    "HD", "LOW", "MCD", "SBUX", "NKE", "TGT", "COST",
    "CAT", "DE", "HON", "GE", "MMM", "UPS", "FDX", "LMT", "RTX",
    "CVX", "COP", "T", "VZ", "CMCSA", "CSCO", "IBM", "TXN",
    "V", "MA", "PYPL", "GS", "MS", "C", "WFC", "AXP", "SCHW", "F", "GM", "BLK",
]
