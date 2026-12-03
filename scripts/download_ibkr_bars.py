"""Download multi-year 5-minute bars from IBKR (TWS / IB Gateway running, API enabled, IBKR Pro).

Usage: python scripts/download_ibkr_bars.py 20230101 20261202 [SYMBOL ...] [--port 7496]
~12 s per symbol-month (IBKR pacing): 16 symbols x 48 months is about 2.5 hours. Resumable.
"""
import sys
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
    ibkr.download_bars(syms or UNIVERSE, start, end, port=port)


if __name__ == "__main__":
    main()
