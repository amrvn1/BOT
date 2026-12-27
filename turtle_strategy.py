"""Canonical Turtle breakout rules as specified for this task.

The TradingView Pine source is not present, so this is not Pine-parity
verified. It implements the user-published 20/10/ATR rules and day wrapper.
"""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd

from trading_day import completed_trading_days, ny_trading_day


def wilder_atr20(daily: pd.DataFrame) -> pd.Series:
    high = pd.to_numeric(daily["high"], errors="coerce")
    low = pd.to_numeric(daily["low"], errors="coerce")
    close = pd.to_numeric(daily["close"], errors="coerce")
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    seed = true_range.iloc[:20].mean()
    atr = pd.Series(index=daily.index, dtype="float64")
    if len(daily) >= 20:
        atr.iloc[19] = seed
    for i in range(20, len(daily)):
        atr.iloc[i] = (atr.iloc[i - 1] * 19.0 + true_range.iloc[i]) / 20.0
    return atr


def turtle_entry_fill(band: float, open_price: float,
                      fill_mode: str = "conservative") -> float:
    entry = max(float(band), float(open_price))
    if fill_mode == "idealized":
        return float(band)
    return float(entry)


def turtle_breakout(df: pd.DataFrame,
                    entry_window: int = 20,
                    exit_window: int = 10,
                    atr_window: int = 20) -> pd.DataFrame:
    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work["_trading_day"] = work["time"].apply(ny_trading_day)
    daily = completed_trading_days(work)
    if daily.empty:
        return pd.DataFrame()

    daily["20_day_high"] = daily["high"].rolling(entry_window).max().shift(1)
    daily["20_day_low"] = daily["low"].rolling(exit_window).min().shift(1)
    daily["10_day_low"] = daily["low"].rolling(exit_window).min().shift(1)
    daily["wilder_atr"] = wilder_atr20(daily)

    daily["long_signal"] = 0
    daily["position"] = 0
    daily["entry"] = np.nan
    daily["fixed_stop"] = np.nan
    daily["active_exit"] = np.nan

    in_position = False
    stop = np.nan
    entry = np.nan
    for i in range(len(daily)):
        trading_day = pd.Timestamp(daily["trading_day"].iloc[i])
        is_weekend = trading_day.weekday() >= 5
        band = daily["20_day_high"].iloc[i]
        close = daily["close"].iloc[i]
        open_price = daily["open"].iloc[i]
        exit_band = daily["10_day_low"].iloc[i]
        atr = daily["wilder_atr"].iloc[i]

        if is_weekend:
            in_position = False
            stop = np.nan
            entry = np.nan

        signal_valid = (
            not np.isnan(band)
            and close > band
        )
        daily.loc[i, "long_signal"] = 1 if signal_valid else 0

        if not in_position and signal_valid:
            in_position = True
            entry = turtle_entry_fill(band, open_price, "conservative")
            daily.loc[i, "entry"] = entry
            if not np.isnan(atr):
                stop = entry - 2.0 * atr
                daily.loc[i, "fixed_stop"] = stop

        if in_position:
            exit_stop = stop if not np.isnan(stop) else -np.inf
            active_exit = max(exit_band if not np.isnan(exit_band) else -np.inf, exit_stop)
            daily.loc[i, "active_exit"] = active_exit
            daily.loc[i, "fixed_stop"] = stop
            daily.loc[i, "position"] = 1
            if close < active_exit:
                in_position = False
                daily.loc[i, "position"] = 0
                stop = np.nan
                entry = np.nan

    return daily


def turtle_long_only_fill(entry: float, open_price: float,
                          fill_mode: str) -> float:
    if fill_mode == "idealized":
        return float(entry)
    return max(float(entry), float(open_price))


def turtle_channel_exit_fill(exit_band: float, open_price: float,
                             fill_mode: str) -> float:
    if fill_mode == "idealized":
        return float(exit_band)
    return float(open_price) if float(open_price) < float(exit_band) else float(exit_band)
