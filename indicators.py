"""Indicator implementations and hand-verifiable trading math."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd


class WilderRSI:
    def __init__(self, period: int = 14):
        self.period = int(period)

    def calculate(self, close: pd.Series) -> pd.Series:
        delta = pd.to_numeric(close, errors="coerce").diff()
        gains = delta.where(delta > 0, 0.0)
        losses = (-delta.where(delta < 0, 0.0))
        out = pd.Series(np.nan, index=close.index, dtype="float64")
        if len(close) <= self.period:
            return out
        avg_gain = gains.iloc[1:self.period + 1].mean()
        avg_loss = losses.iloc[1:self.period + 1].mean()
        out.iloc[self.period] = (
            100.0 if avg_loss == 0
            else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        )
        for i in range(self.period + 1, len(close)):
            avg_gain = ((avg_gain * (self.period - 1)) + gains.iloc[i]) / self.period
            avg_loss = ((avg_loss * (self.period - 1)) + losses.iloc[i]) / self.period
            if avg_loss == 0:
                out.iloc[i] = 100.0
            else:
                out.iloc[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        return out


class WilderADX:
    def __init__(self, period: int = 14):
        self.period = int(period)

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        high = pd.to_numeric(df["high"], errors="coerce")
        low = pd.to_numeric(df["low"], errors="coerce")
        close = pd.to_numeric(df["close"], errors="coerce")
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ], axis=1).max(axis=1)
        out = pd.Series(np.nan, index=df.index, dtype="float64")
        if len(df) <= self.period:
            return out
        atr = tr.iloc[1:self.period + 1].sum()
        plus_dm_seed = plus_dm.iloc[1:self.period + 1].sum()
        minus_dm_seed = minus_dm.iloc[1:self.period + 1].sum()
        plus_di = 100.0 * plus_dm_seed / atr if atr else np.nan
        minus_di = 100.0 * minus_dm_seed / atr if atr else np.nan
        dx_values = []
        if np.isfinite(plus_di) and np.isfinite(minus_di):
            denom = plus_di + minus_di
            dx_values.append(100.0 * abs(plus_di - minus_di) / denom if denom else np.nan)
        adx_seed = np.nanmean(dx_values) if dx_values else np.nan
        if np.isfinite(adx_seed):
            out.iloc[self.period] = adx_seed
        atr = tr.iloc[1:self.period + 1].sum()
        for i in range(self.period + 1, len(df)):
            atr = atr - atr / self.period + tr.iloc[i]
            plus_dm_seed = plus_dm_seed - plus_dm_seed / self.period + plus_dm.iloc[i]
            minus_dm_seed = minus_dm_seed - minus_dm_seed / self.period + minus_dm.iloc[i]
            plus_di = 100.0 * plus_dm_seed / atr if atr else np.nan
            minus_di = 100.0 * minus_dm_seed / atr if atr else np.nan
            denom = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / denom if denom and np.isfinite(denom) else np.nan
            if np.isfinite(dx):
                if np.isnan(out.iloc[i - 1]):
                    out.iloc[i] = dx
                else:
                    out.iloc[i] = (out.iloc[i - 1] * (self.period - 1) + dx) / self.period
        return out


def bollinger_population_width(close: pd.Series, window: int = 20) -> pd.Series:
    mean = pd.to_numeric(close, errors="coerce").rolling(window).mean()
    std = pd.to_numeric(close, errors="coerce").rolling(window).std(ddof=0)
    return (4.0 * std) / mean


def sharpe_status(returns: Iterable[float]) -> dict:
    values = np.asarray(list(returns), dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"status": "unavailable", "value": None, "reason": "empty returns"}
    dispersion = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if not np.isfinite(dispersion) or dispersion == 0.0:
        return {"status": "unavailable", "value": None, "reason": "zero dispersion"}
    value = float(np.mean(values) / dispersion)
    if not np.isfinite(value):
        return {"status": "unavailable", "value": None, "reason": "overflowing annualization"}
    return {"status": "available", "value": value, "reason": None}


def validate_ohlc(df: pd.DataFrame) -> list[str]:
    issues = []
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        issues.append("missing columns: " + ",".join(sorted(missing)))
        return issues
    if df["time"].duplicated().any():
        issues.append("duplicate timestamps")
    parsed = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if parsed.isna().any():
        issues.append("invalid timestamps")
    if not parsed.is_monotonic_increasing:
        issues.append("out-of-order timestamps")
    numeric = df[list(required - {"time"})].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        issues.append("non-finite OHLC")
    if (numeric <= 0).any().any():
        issues.append("non-positive OHLC")
    if (numeric["high"] < numeric["low"]).any():
        issues.append("high below low")
    if (numeric["high"] < numeric["open"]).any() or (numeric["high"] < numeric["close"]).any():
        issues.append("high below open/close")
    if (numeric["low"] > numeric["open"]).any() or (numeric["low"] > numeric["close"]).any():
        issues.append("low above open/close")
    return issues


def leverage_stop_out(equity: float, used_margin: float,
                      stop_out_level: float) -> bool:
    if equity <= 0:
        return False
    remaining_fraction = (equity - used_margin) / equity
    return remaining_fraction >= stop_out_level


def swap_charge(entry_time: str, exit_time: str, direction: str,
                long_swap_pips: float, short_swap_pips: float,
                pip_size: float, broker_timezone: str = "UTC") -> dict:
    entry = pd.Timestamp(entry_time)
    exit_ = pd.Timestamp(exit_time)
    if entry.tz is None:
        entry = entry.tz_localize("UTC")
    if exit_.tz is None:
        exit_ = exit_.tz_localize("UTC")
    if broker_timezone != "UTC":
        entry = entry.tz_convert(broker_timezone)
        exit_ = exit_.tz_convert(broker_timezone)

    rollover_count = 0
    triple_swap_count = 0
    current = entry.normalize()
    while current <= exit_.normalize():
        rollover = current + pd.Timedelta(hours=22)
        if rollover.tz is None:
            rollover = rollover.tz_localize("UTC")
        if entry <= rollover <= exit_ and current.weekday() < 5:
            rollover_count += 1
            if current.weekday() == 2:
                triple_swap_count += 1
        current += pd.Timedelta(days=1)

    pips = long_swap_pips if str(direction).upper() == "BUY" else short_swap_pips
    pips = pips * rollover_count
    if triple_swap_count:
        pips += (pips / max(rollover_count, 1)) * 2.0 * triple_swap_count
    return {
        "rollover_count": rollover_count,
        "triple_swap_count": triple_swap_count,
        "swap_pips": pips,
        "swap_price": pips * pip_size,
    }
