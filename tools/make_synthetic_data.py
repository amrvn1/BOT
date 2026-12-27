"""Generate synthetic M15 + H1 OHLCV files for harness testing only.

This data is fake. Do not use it to judge whether the strategy has an edge.
Use real MT5 exports for a real gate decision.

Example:
    python tools/make_synthetic_data.py --out-dir data/synthetic5 --years 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = {
    "EURUSD": (1.10, 0.07),
    "GBPUSD": (1.27, 0.09),
    "AUDUSD": (0.66, 0.09),
    "USDJPY": (150.0, 0.08),
    "USDCAD": (1.36, 0.07),
}

BARS_PER_YEAR = 365 * 96


def make_symbol(symbol: str, start_price: float, annual_vol: float,
                years: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(round(years * BARS_PER_YEAR))
    # Regime-switching drift plus volatility clusters: some trend, some range.
    regime = np.zeros(n, dtype=int)
    for i in range(1, n):
        if rng.random() < 0.0025:
            regime[i] = 1 - regime[i - 1]
        else:
            regime[i] = regime[i - 1]
    step_vol = annual_vol / np.sqrt(BARS_PER_YEAR)
    vol = step_vol * (0.7 + 0.6 * np.abs(np.sin(np.arange(n) / 900.0)))
    # Multi-day trends (up or down) strong enough for the breakout gate.
    drift = np.where(regime == 1, 0.00018, -0.00018)
    rets = drift + rng.normal(0.0, vol)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.r_[start_price, close[:-1]]
    wick = np.abs(rng.normal(0.0, step_vol * 0.5, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    low = np.minimum(low, np.minimum(open_, close) * 0.999)
    time = pd.date_range("2022-01-03 00:00:00", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({
        "time": time,
        "open": open_, "high": high, "low": low, "close": close,
        "tick_volume": rng.integers(80, 1500, n),
    })


def to_h1(m15: pd.DataFrame) -> pd.DataFrame:
    return (
        m15.set_index("time")
        .resample("1h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min",
              "close": "last", "tick_volume": "sum"})
        .dropna()
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/synthetic5")
    parser.add_argument("--years", type=float, default=3.0)
    parser.add_argument("--timeframe", choices=("M1", "M5", "M15", "M30"), default="M15")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timeframe = args.timeframe.upper()
    timeframe_minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30}[timeframe]
    bars_per_year = int(round(365 * 24 * 60 / timeframe_minutes))
    for idx, (symbol, (price, vol)) in enumerate(SYMBOLS.items()):
        rng = np.random.default_rng(100 + idx)
        n = int(round(args.years * bars_per_year))
        step_vol = vol / np.sqrt(bars_per_year)
        rets = rng.normal(0.0, step_vol, n)
        close = price * np.exp(np.cumsum(rets))
        open_ = np.r_[price, close[:-1]]
        wick = np.abs(rng.normal(0.0, step_vol * 0.5, n)) * close
        high = np.maximum(open_, close) + wick
        low = np.minimum(open_, close) - wick
        time = pd.date_range("2022-01-03 00:00:00", periods=n, freq=f"{timeframe_minutes}min", tz="UTC")
        bars = pd.DataFrame({
            "time": time,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(80, 1500, n),
        })
        bars.to_csv(out / f"{symbol}_{timeframe}.csv", index=False)
        to_h1(bars).to_csv(out / f"{symbol}_H1.csv", index=False)
        print(f"{symbol}: {len(bars)} {timeframe} bars, {bars['time'].iloc[0]} -> {bars['time'].iloc[-1]}")


if __name__ == "__main__":
    main()
