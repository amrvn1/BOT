"""Shared feature and label pipeline used by the live engine and backtester."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


FEATURES = [
    "return", "ema_10", "ema_20", "ema_50", "momentum",
    "volatility", "rsi", "atr", "volume_change", "bb_width",
    "macd_hist", "adx", "htf_trend", "htf_ema_gap", "htf_return",
    "hour", "day_of_week",
]

TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

# Five preset bundles for how easily the bot enters a trade. Tier 4 is the
# original default. Shared by the live engine and the backtester so both paths
# resolve Entry Strictness identically.
STRICTNESS_TIERS = {
    1: {
        "name": "Very Loose",
        "description": (
            "Most trades, least confirmation. ADX trend threshold lowered to 15 "
            "(reacts to weak trends), AI confirmation OFF (the deterministic "
            "breakout/EMA signal trades on its own), min confidence 40%, spread "
            "cap widened to 60 points, breakout lookback shortened to 10 candles "
            "(recent highs/lows break more easily), higher-timeframe trend filter "
            "and correlation guard OFF. Expect more trades and more losing ones — "
            "use small size and watch it closely."
        ),
        "settings": {
            "regime_adx_trend_threshold": 15.0,
            "require_ai_confirmation": False,
            "min_confidence": 0.40,
            "max_spread_points": 60,
            "breakout_lookback": 10,
            "enable_mtf_confirmation": False,
            "enable_correlation_guard": False,
        },
    },
    2: {
        "name": "Loose",
        "description": (
            "ADX trend threshold 18, AI confirmation OFF, min confidence 45%, "
            "spread cap 50 points, breakout lookback 14 candles, higher-timeframe "
            "trend filter OFF, correlation guard ON. Trades noticeably more often "
            "than default with the AI still logged for reference but not required "
            "to agree."
        ),
        "settings": {
            "regime_adx_trend_threshold": 18.0,
            "require_ai_confirmation": False,
            "min_confidence": 0.45,
            "max_spread_points": 50,
            "breakout_lookback": 14,
            "enable_mtf_confirmation": False,
            "enable_correlation_guard": True,
        },
    },
    3: {
        "name": "Relaxed",
        "description": (
            "ADX trend threshold 20, AI confirmation back ON but only needs 50% "
            "confidence, spread cap 40 points, breakout lookback 16 candles, "
            "higher-timeframe trend filter and correlation guard ON. A middle "
            "ground: somewhat more trades than default, AI still has to agree."
        ),
        "settings": {
            "regime_adx_trend_threshold": 20.0,
            "require_ai_confirmation": True,
            "min_confidence": 0.50,
            "max_spread_points": 40,
            "breakout_lookback": 16,
            "enable_mtf_confirmation": True,
            "enable_correlation_guard": True,
        },
    },
    4: {
        "name": "Standard (default)",
        "description": (
            "The original settings: ADX trend threshold 25, AI confirmation "
            "required at 55% confidence, spread cap 30 points, breakout lookback "
            "20 candles, higher-timeframe trend filter and correlation guard ON. "
            "A real trend, a confirmed breakout, and AI agreement, all at once — "
            "expect it to sit out choppy markets."
        ),
        "settings": {
            "regime_adx_trend_threshold": 25.0,
            "require_ai_confirmation": True,
            "min_confidence": 0.55,
            "max_spread_points": 30,
            "breakout_lookback": 20,
            "enable_mtf_confirmation": True,
            "enable_correlation_guard": True,
        },
    },
    5: {
        "name": "Strict",
        "description": (
            "ADX trend threshold raised to 30 (only strong trends), AI "
            "confirmation required at 65% confidence, spread cap tightened to 20 "
            "points, breakout lookback extended to 25 candles (a more significant "
            "breakout), higher-timeframe trend filter and correlation guard ON. "
            "Fewer trades than default, each one more filtered."
        ),
        "settings": {
            "regime_adx_trend_threshold": 30.0,
            "require_ai_confirmation": True,
            "min_confidence": 0.65,
            "max_spread_points": 20,
            "breakout_lookback": 25,
            "enable_mtf_confirmation": True,
            "enable_correlation_guard": True,
        },
    },
}


def apply_strictness_preset(config: dict) -> dict:
    """Return a copy of config with the selected Entry Strictness tier applied.

    The tier bundle is applied first, then any explicit keys from config win.
    """
    tier = config.get("strictness_tier")
    out = dict(config)
    if tier in STRICTNESS_TIERS:
        for key, value in STRICTNESS_TIERS[tier]["settings"].items():
            out.setdefault(key, value)
            if key not in config:
                out[key] = value
    return out


def regime_strategy_signal(row: pd.Series, ai_signal: str, confidence: float,
                           cfg: dict) -> tuple[str, str]:
    """Shared deterministic trend/breakout gate used by live and backtest."""
    required = {"close", "rsi", "adx", "regime_ema_fast", "regime_ema_slow", "breakout_high", "breakout_low"}
    if any(name not in row or pd.isna(row[name]) for name in required):
        return "HOLD", "INSUFFICIENT_DATA"

    adx = float(row["adx"])
    close = float(row["close"])
    fast = float(row["regime_ema_fast"])
    slow = float(row["regime_ema_slow"])
    candidate = "HOLD"
    reason = "NON_TREND_REGIME"

    if adx >= float(cfg.get("regime_adx_trend_threshold", 25.0)):
        if close > float(row["breakout_high"]) and fast > slow:
            candidate, reason = "BUY", "TREND_BREAKOUT_UP"
        elif close < float(row["breakout_low"]) and fast < slow:
            candidate, reason = "SELL", "TREND_BREAKOUT_DOWN"
        else:
            reason = "TREND_NO_CONFIRMED_BREAKOUT"
    elif (cfg.get("strategy_mode", "regime_hybrid") == "regime_hybrid"
          and cfg.get("enable_mean_reversion_regime", False)
          and adx < float(cfg.get("regime_adx_range_threshold", 20.0))):
        rsi = float(row["rsi"])
        if rsi <= float(cfg.get("mean_reversion_rsi_low", 30.0)) and close < fast:
            candidate, reason = "BUY", "RANGE_MEAN_REVERSION_LOW"
        elif rsi >= float(cfg.get("mean_reversion_rsi_high", 70.0)) and close > fast:
            candidate, reason = "SELL", "RANGE_MEAN_REVERSION_HIGH"
        else:
            reason = "RANGE_NO_CONFIRMED_REVERSION"

    if candidate != "HOLD" and cfg.get("require_ai_confirmation", True):
        if ai_signal != candidate or confidence < float(cfg.get("min_confidence", 0.55)):
            return "HOLD", f"AI_CONFIRMATION_FAILED:{reason}"
    return candidate, reason


def feature_names(timeframe: str = "M15") -> list[str]:
    """Return model inputs; calendar fields are noise on H4/D1 bars."""
    if str(timeframe).upper() in {"H4", "D1"}:
        return [name for name in FEATURES if name not in {"hour", "day_of_week"}]
    return list(FEATURES)


def pip_size(symbol: str = "EURUSD", configured: Optional[float] = None) -> float:
    if configured and configured > 0:
        return float(configured)
    return 0.01 if symbol.upper().endswith("JPY") else 0.0001


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * plus_dm.rolling(period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(period).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()


def _base_features(df: pd.DataFrame, ema_fast: int = 21, ema_slow: int = 89,
                   breakout_lookback: int = 20) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    out["return"] = close.pct_change()
    ema10 = close.ewm(span=10, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    # Relative features do not drift with the absolute price level.
    out["ema_10"] = close / ema10 - 1.0
    out["ema_20"] = close / ema20 - 1.0
    out["ema_50"] = close / ema50 - 1.0
    out["momentum"] = close.pct_change(10)
    out["volatility"] = out["return"].rolling(20).std()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    out["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    true_range = pd.concat([
        out["high"] - out["low"],
        (out["high"] - close.shift()).abs(),
        (out["low"] - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr_abs = true_range.rolling(14).mean()
    # ATR is explicitly expressed as a percentage of price.
    out["atr"] = atr_abs / close
    out["volume_change"] = out["tick_volume"].pct_change()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["bb_width"] = (4 * std20) / sma20

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    out["adx"] = _adx(out)
    # Raw deterministic strategy columns are kept outside FEATURES so older
    # serialized models remain compatible while the entry gate can use them.
    # Strategy-gate columns (not model inputs). They follow the configured values so the
    # Entry Strictness presets (breakout lookback, EMAs) actually change behaviour.
    breakout_lookback = max(2, int(breakout_lookback))
    out["regime_ema_fast"] = close.ewm(span=int(ema_fast), adjust=False).mean()
    out["regime_ema_slow"] = close.ewm(span=int(ema_slow), adjust=False).mean()
    out["breakout_high"] = out["high"].rolling(breakout_lookback).max().shift(1)
    out["breakout_low"] = out["low"].rolling(breakout_lookback).min().shift(1)
    out["hour"] = out["time"].dt.hour
    out["day_of_week"] = out["time"].dt.dayofweek
    return out


def create_features(df: pd.DataFrame, htf_df: Optional[pd.DataFrame] = None,
                    timeframe: str = "M15", ema_fast: int = 21, ema_slow: int = 89,
                    breakout_lookback: int = 20, htf_timeframe: str = "H1") -> pd.DataFrame:
    """Create relative base features and leak-safe higher-timeframe features.

    `htf_df` must contain completed higher-timeframe bars stamped by open time
    (MT5 convention). Each HTF bar is aligned by its close time
    (`open_time + htf_duration`) against each base bar's close time
    (`open_time + base_duration`), so a base bar only ever sees HTF bars that
    have already closed at or before the base bar closes.
    """
    out = _base_features(df, ema_fast, ema_slow, breakout_lookback)
    out["htf_trend"] = np.nan
    out["htf_ema_gap"] = np.nan
    out["htf_return"] = np.nan
    if htf_df is not None and len(htf_df):
        htf = _base_features(htf_df)
        htf_fast = htf["close"].ewm(span=50, adjust=False).mean()
        htf_slow = htf["close"].ewm(span=200, adjust=False).mean()
        htf["_htf_ema_gap"] = htf_fast / htf_slow - 1.0
        htf["_htf_trend"] = np.sign(htf["_htf_ema_gap"])
        htf["_htf_return"] = htf["close"].pct_change(3)

        base_delta = pd.Timedelta(minutes=TIMEFRAME_MINUTES.get(str(timeframe).upper(), 15))
        htf_delta = pd.Timedelta(minutes=TIMEFRAME_MINUTES.get(str(htf_timeframe).upper(), 60))

        left = out.copy()
        left["_base_close_time"] = left["time"] + base_delta
        left = left.sort_values("_base_close_time")

        right = htf[["time", "_htf_trend", "_htf_ema_gap", "_htf_return"]].dropna().copy()
        right["_htf_close_time"] = right["time"] + htf_delta
        right = right[["_htf_close_time", "_htf_trend", "_htf_ema_gap", "_htf_return"]].sort_values("_htf_close_time")

        merged = pd.merge_asof(
            left,
            right,
            left_on="_base_close_time",
            right_on="_htf_close_time",
            direction="backward",
        )
        out = merged.drop(columns=["_base_close_time", "_htf_close_time"], errors="ignore")
        out["htf_trend"] = out.pop("_htf_trend")
        out["htf_ema_gap"] = out.pop("_htf_ema_gap")
        out["htf_return"] = out.pop("_htf_return")
    return out


def create_target(
    df: pd.DataFrame,
    horizon: int,
    label_atr_multiplier: float,
    spread_cost_pips: float,
    symbol: str = "EURUSD",
    configured_pip_size: Optional[float] = None,
    legacy_threshold: Optional[float] = None,
) -> pd.Series:
    """Create labels using an ATR-distance hurdle plus round-trip spread.

    The threshold is in price units: ATR absolute distance multiplied by the
    configured ATR multiplier, plus the estimated spread in price units. The
    legacy fixed threshold is accepted only as a compatibility floor.
    """
    future_move = df["close"].shift(-int(horizon)) - df["close"]
    atr_abs = df["atr"] * df["close"]
    hurdle = atr_abs * float(label_atr_multiplier)
    hurdle = hurdle + float(spread_cost_pips) * pip_size(symbol, configured_pip_size)
    if legacy_threshold is not None:
        hurdle = np.maximum(hurdle, float(legacy_threshold) * df["close"])
    target = pd.Series(1, index=df.index, dtype="int64")
    target.loc[future_move > hurdle] = 2
    target.loc[future_move < -hurdle] = 0
    return target
