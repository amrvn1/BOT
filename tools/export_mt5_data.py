"""Export real MT5 history to CSV files for the Increment 5 gate.

Needs the MetaTrader5 Python package and a running MT5 terminal.
The script saves <SYMBOL>_M15.csv and <SYMBOL>_H1.csv in the output folder.
Each file has columns: time,open,high,low,close,tick_volume.

Example:
    python tools/export_mt5_data.py --out-dir data --years 4 \
        --symbols EURUSD,GBPUSD,AUDUSD,USDJPY,USDCAD

Then run the gate:
    python evaluate.py --data-dir data --output reports/increment5_evaluation.json
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DEFAULT_SYMBOLS = "EURUSD,GBPUSD,AUDUSD,USDJPY,USDCAD"
COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]


def _parse_symbols(value: str) -> list[str]:
    return [s.strip().upper() for s in value.split(",") if s.strip()]


def _rates_to_frame(rates) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df[COLUMNS]


def export_symbol(mt5, symbol: str, out_dir: Path, tf_base, tf_h1, base_suffix,
                  start: datetime, end: datetime) -> tuple[int, int]:
    """Export base-timeframe and H1 bars for one symbol."""
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Symbol {symbol} is not available in Market Watch")
    counts = []
    for timeframe, suffix in ((tf_base, base_suffix), (tf_h1, "H1")):
        rates = mt5.copy_rates_range(symbol, timeframe, start, end)
        if rates is None or len(rates) == 0:
            err = mt5.last_error()
            raise RuntimeError(f"No {suffix} data for {symbol}: {err}")
        df = _rates_to_frame(rates)
        path = out_dir / f"{symbol}_{suffix}.csv"
        df.to_csv(path, index=False)
        counts.append(len(df))
        print(f"{symbol} {suffix}: {len(df)} bars -> {path} "
              f"({df['time'].iloc[0]} -> {df['time'].iloc[-1]})")
    return counts[0], counts[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export MT5 M15 and H1 history to CSV for evaluate.py"
    )
    parser.add_argument("--out-dir", default="data", help="Folder for CSV files")
    parser.add_argument("--years", type=float, default=4.0,
                        help="Years of history to export (3 to 5)")
    parser.add_argument("--end", default=None,
                        help="End date YYYY-MM-DD (default: now)")
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS,
                        help="Comma-separated MT5 symbol names")
    parser.add_argument("--timeframe", choices=("M1", "M5", "M15", "M30"), default="M15",
                        help="Base timeframe to export")
    args = parser.parse_args()

    if not 3 <= args.years <= 5:
        print("ERROR: --years must be between 3 and 5.", file=sys.stderr)
        return 2

    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("MetaTrader5 package is not installed. Install it in the venv "
              "with: pip install MetaTrader5", file=sys.stderr)
        return 1

    # MT5 copies rates by UTC timestamp; bar times in the CSV use MT5 server time.
    end = (datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
           if args.end else datetime.now(timezone.utc))
    start = end - timedelta(days=int(args.years * 365.25))

    ok = mt5.initialize()
    if not ok:
        print(f"MT5 initialize failed: {mt5.last_error()}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timeframe_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
    }
    base_suffix = args.timeframe.upper()
    tf_base = timeframe_map[base_suffix]
    failed = []
    try:
        for symbol in _parse_symbols(args.symbols):
            try:
                export_symbol(mt5, symbol, out_dir, tf_base,
                              mt5.TIMEFRAME_H1, base_suffix, start, end)
            except RuntimeError as exc:
                print(f"ERROR {symbol}: {exc}", file=sys.stderr)
                failed.append(symbol)
    finally:
        mt5.shutdown()

    if failed:
        print(f"Failed symbols: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nDone: {out_dir}")
    print("Next: python evaluate.py --data-dir "
          f"{out_dir} --output reports/increment5_evaluation.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
