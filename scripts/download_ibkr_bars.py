"""Download multi-year 5-minute bars from IBKR (TWS / IB Gateway running, API enabled, IBKR Pro).

Usage: python scripts/download_ibkr_bars.py 20230101 20261202 [SYMBOL ...] [--port 7496]
~12 s per symbol-month (IBKR pacing): 16 symbols x 48 months is about 2.5 hours. Resumable.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gexlab.data import ibkr  # noqa: E402
from gexlab.universe import UNIVERSE  # noqa: E402


def main():
    args = sys.argv[1:]
    port = 7496
    if "--port" in args:
        k = args.index("--port")
        port = int(args[k + 1])
        del args[k:k + 2]
    start, end, *syms = args
    # TWS restarts daily and disconnects over weekend maintenance; the download is resumable
    # (finished months are cached), so on a disconnect wait and reconnect.
    for attempt in range(30):
        try:
            ibkr.download_bars(syms or UNIVERSE, start, end, port=port)
            return
        except (ConnectionError, ConnectionRefusedError, TimeoutError, OSError) as e:
            print(f"connection lost ({e}); retrying in 2 min (attempt {attempt + 1}/30) ...", flush=True)
            time.sleep(120)
    print("gave up: is TWS running and logged in?")


if __name__ == "__main__":
    main()
