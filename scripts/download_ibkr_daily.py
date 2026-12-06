"""Download ~4 years of regular-hours DAILY bars from IBKR (TWS running, API enabled).

Usage: python scripts/download_ibkr_daily.py [SYMBOL ...] [--port 7496]
Default symbols: the BROAD research list (50 large caps). ~11 s per symbol.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import ibkr  # noqa: E402
from gexlab.universe import BROAD  # noqa: E402


def main():
    args = sys.argv[1:]
    port = 7496
    if "--port" in args:
        k = args.index("--port")
        port = int(args[k + 1])
        del args[k:k + 2]
    syms = args or BROAD
    for attempt in range(10):
        todo = [s for s in syms if not (ibkr.CACHE_DAILY / f"{s}.csv").exists()] if attempt else syms
        try:
            ibkr.download_daily(todo, port=port)
            return
        except (ConnectionError, ConnectionRefusedError, TimeoutError, OSError) as e:
            print(f"connection lost ({e}); retrying in 2 min (attempt {attempt + 1}/10) ...", flush=True)
            time.sleep(120)
    print("gave up: is TWS running and logged in?")


if __name__ == "__main__":
    main()
