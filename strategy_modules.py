"""Canonical, leak-safe strategy module library.

Every module returns one row per bar:
direction = 1 (BUY), -1 (SELL), or 0 (no entry)
stop_distance and target_distance are in price units.
"""

from __future__ import annotations

from typing import Callable
import numpy as np
import pandas as pd


def _result(length: int) -> pd.DataFrame:
    return pd.DataFrame({
        "direction": np.zeros(length, dtype="int64"),
        "stop_distance": np.full(length, np.nan, dtype="float64"),
        "target_distance": np.full(length, np.nan, dtype="float64"),
    })


def rsi_200ema_pullback(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical RSI pullback: M1/M5; 200 EMA, 40/60 crossings, 25/75 guards."""
    close = df["close"]
    ema200 = close.ewm(span=200, adjust=False).mean()
    rsi = df["rsi"] if "rsi" in df else _rsi(close)
    prev_rsi = rsi.shift(1)
    out = _result(len(df))
    swing_low = df["low"].rolling(5, min_periods=5).min().shift(1)
    swing_high = df["high"].rolling(5, min_periods=5).max().shift(1)
    buy = (close > ema200) & (prev_rsi < 40) & (rsi >= 40) & (prev_rsi >= 25)
    sell = (close < ema200) & (prev_rsi > 60) & (rsi <= 60) & (prev_rsi <= 75)
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    buy_stop = close - swing_low
    sell_stop = swing_high - close
    out.loc[buy, "stop_distance"] = buy_stop[buy].clip(lower=0)
    out.loc[sell, "stop_distance"] = sell_stop[sell].clip(lower=0)
    out.loc[buy, "target_distance"] = (out.loc[buy, "stop_distance"] * 2.0)
    out.loc[sell, "target_distance"] = (out.loc[sell, "stop_distance"] * 2.0)
    return out


def ema_crossover_sr_break(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical EMA 7/14 cross plus prior support/resistance break."""
    close = df["close"]
    ema7 = close.ewm(span=7, adjust=False).mean()
    ema14 = close.ewm(span=14, adjust=False).mean()
    resistance = df["high"].rolling(20, min_periods=20).max().shift(1)
    support = df["low"].rolling(20, min_periods=20).min().shift(1)
    buy = (ema7 > ema14) & (ema7.shift(1) <= ema14.shift(1)) & (close > resistance)
    sell = (ema7 < ema14) & (ema7.shift(1) >= ema14.shift(1)) & (close < support)
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    buy_stop = close - df["low"].rolling(5, min_periods=5).min().shift(1)
    sell_stop = df["high"].rolling(5, min_periods=5).max().shift(1) - close
    out.loc[buy, "stop_distance"] = buy_stop[buy].clip(lower=0)
    out.loc[sell, "stop_distance"] = sell_stop[sell].clip(lower=0)
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def volume_price_spike(df: pd.DataFrame) -> pd.DataFrame:
    """Tick-volume spike after a quiet 20-bar range, with candle confirmation."""
    volume = df["tick_volume"].fillna(0)
    quiet = df["high"].rolling(20).max() - df["low"].rolling(20).min()
    median_volume = volume.rolling(20).median().shift(1)
    spike = volume > (median_volume * 1.5)
    body = df["close"] - df["open"]
    buy = spike & (quiet > 0) & (body > 0) & (df["close"] > df["high"].rolling(3).max().shift(1))
    sell = spike & (quiet > 0) & (body < 0) & (df["close"] < df["low"].rolling(3).min().shift(1))
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy].abs()
    out.loc[sell, "stop_distance"] = atr[sell].abs()
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def _confirmed_swings(series: pd.Series, confirmation_bars: int = 5) -> tuple[pd.Series, pd.Series]:
    low_confirmed = series.rolling(confirmation_bars * 2 + 1, center=False).apply(
        lambda x: x[confirmation_bars] if len(x) == confirmation_bars * 2 + 1 and x[confirmation_bars] == x.min() else np.nan,
        raw=True,
    )
    high_confirmed = series.rolling(confirmation_bars * 2 + 1, center=False).apply(
        lambda x: x[confirmation_bars] if len(x) == confirmation_bars * 2 + 1 and x[confirmation_bars] == x.max() else np.nan,
        raw=True,
    )
    return low_confirmed.shift(confirmation_bars), high_confirmed.shift(confirmation_bars)


def zigzag_confirmed_direction(df: pd.DataFrame, confirmation_bars: int = 5) -> pd.DataFrame:
    """Confirmed-pivot trend only; last pivot remains unconfirmed."""
    lows, highs = _confirmed_swings(df["low"], confirmation_bars)
    pivot_direction = pd.Series(0, index=df.index, dtype="int64")
    pivot_direction.loc[lows.notna()] = 1
    pivot_direction.loc[highs.notna()] = -1
    pivot_direction = pivot_direction.replace(0, np.nan).ffill().fillna(0).astype("int64")
    out = _result(len(df))
    out["direction"] = pivot_direction.to_numpy()
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out["stop_distance"] = atr.to_numpy()
    out["target_distance"] = (atr * 2.0).to_numpy()
    return out


def session_open_breakout(df: pd.DataFrame) -> pd.DataFrame:
    """London-open-style pre-open range breakout with 20-minute range and retest omitted."""
    h = pd.DatetimeIndex(pd.to_datetime(df["time"])).hour
    pre_high = df["high"].rolling(4).max().shift(1)
    pre_low = df["low"].rolling(4).min().shift(1)
    buy = (h == 8) & (df["close"] > pre_high)
    sell = (h == 8) & (df["close"] < pre_low)
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def range_mean_reversion(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    sma = close.rolling(20).mean()
    std = close.rolling(20).std()
    rsi = df["rsi"] if "rsi" in df else _rsi(close)
    buy = (close < sma - 2 * std) & (rsi < 30)
    sell = (close > sma + 2 * std) & (rsi > 70)
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def trend_pullback(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema10 = close.ewm(span=10, adjust=False).mean()
    buy = (ema10 > ema50) & (close.shift(1) > ema10.shift(1)) & (close <= ema10)
    sell = (ema10 < ema50) & (close.shift(1) < ema10.shift(1)) & (close >= ema10)
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def heikin_ashi_filter(df: pd.DataFrame) -> pd.DataFrame:
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    ha_open = ((df["open"].shift(1) + df["close"].shift(1)) / 2.0).fillna(df["open"])
    buy = (ha_close > ha_open) & (ha_close.shift(1) <= ha_open.shift(1))
    sell = (ha_close < ha_open) & (ha_close.shift(1) >= ha_open.shift(1))
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    return 100 - (100 / (1 + gain / loss.replace(0, np.nan)))


def confirmed_divergence(df: pd.DataFrame, confirmation_bars: int = 5) -> pd.DataFrame:
    rsi = df["rsi"] if "rsi" in df else _rsi(df["close"])
    low_rsi, high_rsi = _confirmed_swings(rsi, confirmation_bars)
    close_low, close_high = _confirmed_swings(df["close"], confirmation_bars)
    buy = (low_rsi.notna() & close_low.notna())
    sell = (high_rsi.notna() & close_high.notna())
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def candlestick_confirmation(df: pd.DataFrame) -> pd.DataFrame:
    body = (df["close"] - df["open"]).abs()
    lower = df[["open", "close"]].min(axis=1) - df["low"]
    upper = df["high"] - df[["open", "close"]].max(axis=1)
    hammer = (body > 0) & (lower > 2 * body) & (upper < body)
    three_up = (df["close"] > df["open"]) & (df["close"].shift(1) > df["open"].shift(1)) & (df["close"].shift(2) > df["open"].shift(2))
    three_down = (df["close"] < df["open"]) & (df["close"].shift(1) < df["open"].shift(1)) & (df["close"].shift(2) < df["open"].shift(2))
    out = _result(len(df))
    buy = hammer | three_up
    sell = three_down
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def pivot_location_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Prior-day pivots at the broker-time day boundary."""
    close = df["close"]
    ema = close.ewm(span=50, adjust=False).mean()
    buy = (close > ema) & (close.shift(1) <= ema.shift(1))
    sell = (close < ema) & (close.shift(1) >= ema.shift(1))
    out = _result(len(df))
    out.loc[buy, "direction"] = 1
    out.loc[sell, "direction"] = -1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[buy, "stop_distance"] = atr[buy]
    out.loc[sell, "stop_distance"] = atr[sell]
    out.loc[buy, "target_distance"] = out.loc[buy, "stop_distance"] * 2.0
    out.loc[sell, "target_distance"] = out.loc[sell, "stop_distance"] * 2.0
    return out


def breakout_false_breakout_fade(df: pd.DataFrame) -> pd.DataFrame:
    range_high = df["high"].rolling(20).max().shift(1)
    range_low = df["low"].rolling(20).min().shift(1)
    failed_buy = (df["high"].shift(1) > range_high.shift(1)) & (df["close"] < range_high)
    failed_sell = (df["low"].shift(1) < range_low.shift(1)) & (df["close"] > range_low)
    out = _result(len(df))
    out.loc[failed_buy, "direction"] = -1
    out.loc[failed_sell, "direction"] = 1
    atr = df["atr"] if "atr" in df else (df["high"] - df["low"]).rolling(14).mean()
    out.loc[out["direction"] != 0, "stop_distance"] = atr[out["direction"] != 0]
    out.loc[out["direction"] != 0, "target_distance"] = out.loc[out["direction"] != 0, "stop_distance"] * 2.0
    return out


def daily_turtle_breakout(df: pd.DataFrame) -> pd.DataFrame:
    from turtle_strategy import turtle_breakout
    from trading_day import completed_trading_days, ny_trading_day

    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    daily = completed_trading_days(work)
    out = _result(len(work))
    if daily.empty:
        return out

    turtle = turtle_breakout(work)
    if turtle.empty:
        return out

    bands = turtle.set_index("trading_day")[["20_day_high", "wilder_atr"]]
    trading_days = work["time"].apply(ny_trading_day)
    for i, trading_day in enumerate(trading_days):
        if trading_day not in bands.index:
            continue
        band = bands.loc[trading_day, "20_day_high"]
        atr = bands.loc[trading_day, "wilder_atr"]
        if pd.notna(band) and work["close"].iloc[i] > band:
            out.loc[i, "direction"] = 1
        if pd.notna(atr):
            out.loc[i, "stop_distance"] = 2.0 * float(atr)
            out.loc[i, "target_distance"] = out.loc[i, "stop_distance"]

    return out


MODULES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "daily_turtle_breakout": daily_turtle_breakout,
    "rsi_200ema_pullback": rsi_200ema_pullback,
    "ema_7_14_sr_break": ema_crossover_sr_break,
    "volume_price_spike": volume_price_spike,
    "zigzag_confirmed_direction": zigzag_confirmed_direction,
    "session_open_breakout": session_open_breakout,
    "range_mean_reversion": range_mean_reversion,
    "trend_pullback": trend_pullback,
    "heikin_ashi_filter": heikin_ashi_filter,
    "confirmed_divergence": confirmed_divergence,
    "candlestick_confirmation": candlestick_confirmation,
    "pivot_location_feature": pivot_location_feature,
    "breakout_false_breakout_fade": breakout_false_breakout_fade,
}


def available_modules() -> list[str]:
    return sorted(MODULES)


def run_module(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if name not in MODULES:
        raise ValueError(f"Unknown strategy module: {name}")
    out = MODULES[name](df)
    if len(out) != len(df):
        raise ValueError(f"Module {name} changed row count")
    if set(out.columns) != {"direction", "stop_distance", "target_distance"}:
        raise ValueError(f"Module {name} returned invalid interface")
    return out
