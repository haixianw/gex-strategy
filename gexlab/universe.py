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
