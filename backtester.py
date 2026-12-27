"""
backtester.py - Cost-aware, expanding walk-forward evaluator for MT5 AI Bot.

This module is deliberately independent of MetaTrader5 and never places orders.
It consumes OHLCV CSV data exported from MT5 (or a DataFrame) and evaluates the
same RandomForest/HistGradientBoosting model family used by bot_engine.py.

Example:
    python backtester.py --csv EURUSD_M15.csv --symbol EURUSD --output report.json

CSV requirements: time, open, high, low, close, tick_volume. The time column
may be epoch seconds or an ISO datetime string.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from feature_pipeline import FEATURES, STRICTNESS_TIERS
from feature_pipeline import create_features as _shared_create_features
from feature_pipeline import create_target as _shared_create_target
from feature_pipeline import feature_names, regime_strategy_signal
from cost_model import CostModel, is_stop_triggered, cost_fraction_of_stop, break_even_win_rate, rollover_count
from session_analysis import add_regime_columns, broker_time, classify_session, news_blackout_allows, regime_filter_allows, spread_gate_allows
from context_features import add_context_features
from bug_audit import sharpe_status, swap_charge

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - optional dependency
    xgb = None


DEFAULT_CONFIG = {
    "horizon": 3,
    "threshold": 0.0003,
    "label_atr_multiplier": 0.5,
    "spread_cost_pips_estimate": 1.5,
    "slippage_pips": 0.0,
    "rollover_spread_multiplier": 2.0,
    "quiet_session_spread_pips": 1.0,
    "news_spread_widening_pips": 2.0,
    "commission_pips_round_trip": 0.0,
    "swap_long_pips_per_day": 0.0,
    "swap_short_pips_per_day": 0.0,
    "fill_mode": "conservative",
    "atr_sl_multiplier": 1.5,
    "atr_tp_multiplier": 3.0,
    "enable_partial_close": True,
    "partial_close_ratio": 0.5,
    "partial_close_atr": 1.5,
    "enable_trailing_sl": True,
    "trailing_sl_activation_atr": 1.0,
    "trailing_sl_distance_atr": 1.0,
    "time_stop_bars": 0,
    "min_confidence": 0.55,
    "walk_forward_folds": 5,
    "walk_forward_test_size": None,
    "walk_forward_min_train_size": None,
    "walk_forward_purge_bars": None,
    "walk_forward_embargo_bars": 5,
    "enable_ensemble": True,
    "retrain_schedule": "daily",
    "initial_balance": 10_000.0,
    "risk_per_trade": 0.01,
    "enable_drawdown_sizing": True,
    "drawdown_risk_floor": 0.25,
    "drawdown_risk_steps": [[0.02, 0.75], [0.05, 0.5], [0.08, 0.25]],
    "pip_size": None,
    "timeframe": "M15",
    "mtf_confirmation_timeframe": "H1",
    "bars_per_year": 252 * 24 * 4,
    "strategy_mode": "regime_hybrid",
    "regime_adx_trend_threshold": 25.0,
    "regime_adx_range_threshold": 20.0,
    "regime_ema_fast": 21,
    "regime_ema_slow": 89,
    "breakout_lookback": 20,
    "enable_mean_reversion_regime": False,
    "mean_reversion_rsi_low": 30.0,
    "mean_reversion_rsi_high": 70.0,
    "require_ai_confirmation": True,
    "broker_timezone": "UTC",
    "enable_session_filter": False,
    "session_windows": [],
    "enable_rollover_blackout": False,
    "enable_spread_gate": False,
    "spread_gate_fraction": 0.25,
    "enable_regime_filter": False,
    "adx_min": 25.0,
    "atr_percentile_min": 0.20,
    "bb_width_percentile_min": 0.20,
    "enable_news_blackout": False,
    "news_calendar_fetched": True,
    "fail_closed_news_blackout": True,
}


@dataclass
class Trade:
    entry_time: str
    exit_time: str
    direction: str
    entry: float
    exit: float
    stop: float
    target: float
    pnl_pips: float
    pnl_r: float
    exit_reason: str
    confidence: float
    risk_multiplier: float
    partial_price: float = 0.0
    partial_fraction: float = 0.0
    cost_pips: float = 0.0
    cost_fraction_of_stop: float = 0.0
    spread_pips: float = 0.0
    slippage_pips: float = 0.0
    commission_pips: float = 0.0
    swap_pips: float = 0.0


@dataclass
class FoldResult:
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    test_rows: int
    macro_f1: float
    trades: int
    net_pips: float
    net_return_pct: float
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    max_drawdown_pct: float
    ending_balance: float
    trades_per_day: float = 0.0
    average_cost_fraction_of_stop: float = 0.0
    break_even_win_rate: Optional[Dict[str, float]] = None
    sharpe: Optional[Dict[str, Any]] = None


def _pip_size(symbol: str, configured: Optional[float]) -> float:
    if configured and configured > 0:
        return float(configured)
    # Standard FX convention. Non-FX symbols should pass pip_size explicitly.
    return 0.01 if symbol.upper().endswith("JPY") else 0.0001


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return normalize_ohlcv(df)


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize MT5-exported OHLCV data and reject malformed input."""
    out = df.copy()
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")
    if "tick_volume" not in out.columns:
        out["tick_volume"] = 0.0
    if pd.api.types.is_numeric_dtype(out["time"]):
        out["time"] = pd.to_datetime(out["time"], unit="s", utc=True)
    else:
        out["time"] = pd.to_datetime(out["time"], utc=True)
    for col in ["open", "high", "low", "close", "tick_volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out["time"].isna().any():
        raise ValueError("Invalid or mixed timestamp precision")
    if out["time"].duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")
    if not out["time"].is_monotonic_increasing:
        raise ValueError("Out-of-order timestamps are not allowed")
    ohlc = out[["open", "high", "low", "close"]]
    if not np.isfinite(ohlc.to_numpy(dtype=float)).all():
        raise ValueError("OHLC values must be finite")
    out = out.reset_index(drop=True)
    if len(out) < 250:
        raise ValueError("At least 250 chronological bars are required for walk-forward testing")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (out["high"] < out["low"]).any():
        raise ValueError("high below low")
    return out


_TIMEFRAME_RULES = {"M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}


def _resolve_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if config and config.get("strictness_tier") in STRICTNESS_TIERS:
        cfg.update(STRICTNESS_TIERS[config["strictness_tier"]]["settings"])
    if config:
        cfg.update(config)
    return cfg


def create_features(df: pd.DataFrame, timeframe: str = "M15", htf_timeframe: str = "H1",
                    config: Optional[Dict[str, Any]] = None,
                    htf_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create features through the shared pipeline with the real config values."""
    cfg = _resolve_config(config)
    base = normalize_ohlcv(df) if not pd.api.types.is_datetime64_any_dtype(df["time"]) else df.copy()
    htf = htf_df.copy() if htf_df is not None else None
    if htf is None:
        rule = _TIMEFRAME_RULES.get(htf_timeframe)
        if rule and htf_timeframe != timeframe:
            htf = (base.set_index("time").resample(rule, label="left", closed="left")
                   .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
                   .dropna().reset_index())
    return _shared_create_features(
        base, htf, timeframe,
        ema_fast=int(cfg["regime_ema_fast"]),
        ema_slow=int(cfg["regime_ema_slow"]),
        breakout_lookback=int(cfg["breakout_lookback"]),
        htf_timeframe=htf_timeframe,
    )


def evaluate_gate(row: pd.Series, ai_signal: str, confidence: float,
                  config: Dict[str, Any]) -> Tuple[str, str]:
    """Backtest entry point for the live engine's shared strategy gate."""
    return regime_strategy_signal(row, ai_signal, confidence, config)


def regime_allows_entry(row: pd.Series, direction: str, confidence: float, config: Dict[str, Any]) -> bool:
    """Mirror the live bot's trend-breakout gate for reproducible backtests."""
    if config.get("strategy_module_evaluation"):
        return True
    # Older callers may pass a minimal legacy config. Keep those simulations
    # behavior-compatible; run_walk_forward merges DEFAULT_CONFIG and therefore
    # enables the regime gate for the current strategy by default.
    if "strategy_mode" not in config:
        return True
    signal, _reason = evaluate_gate(row, direction, confidence, config)
    return signal == direction


def create_target(df: pd.DataFrame, horizon: int, threshold: Optional[float] = None,
                  label_atr_multiplier: float = 0.5, spread_cost_pips: float = 1.5,
                  symbol: str = "EURUSD", pip_size: Optional[float] = None) -> pd.Series:
    """Cost-aware ATR-plus-spread label; threshold is retained as a compatibility floor."""
    return _shared_create_target(df, horizon, label_atr_multiplier, spread_cost_pips,
                                 symbol, pip_size, threshold)


def _fit_model(X: pd.DataFrame, y: pd.Series, use_ensemble: bool) -> Tuple[Any, Any]:
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=10,
        random_state=42, class_weight="balanced", n_jobs=-1,
    )
    rf.fit(X, y)
    secondary = None
    if use_ensemble:
        try:
            if xgb is not None:
                secondary = xgb.XGBClassifier(
                    n_estimators=100, max_depth=6, learning_rate=0.05,
                    random_state=42, eval_metric="mlogloss", n_jobs=1,
                )
            else:
                secondary = HistGradientBoostingClassifier(
                    max_iter=100, max_depth=8, random_state=42
                )
            secondary.fit(X, y)
        except Exception:
            secondary = None
    return rf, secondary


def _predict(model_pair: Tuple[Any, Any], X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    rf, secondary = model_pair
    classes = np.array([0, 1, 2])

    def aligned(model: Any) -> np.ndarray:
        raw = model.predict_proba(X)
        result = np.zeros((len(X), 3), dtype=float)
        for idx, cls in enumerate(model.classes_):
            if int(cls) in classes:
                result[:, int(cls)] = raw[:, idx]
        return result

    probs = aligned(rf)
    if secondary is not None:
        probs = (probs + aligned(secondary)) / 2.0
    return classes[np.argmax(probs, axis=1)], probs


def _max_drawdown(equity: Iterable[float]) -> float:
    values = np.asarray(list(equity), dtype=float)
    if len(values) == 0:
        return 0.0
    peaks = np.maximum.accumulate(values)
    return float(np.max((peaks - values) / peaks) * 100.0)


def _trade_metrics(trades: List[Trade], initial_balance: float, risk_per_trade: float) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0, "net_pips": 0.0, "net_return_pct": 0.0,
            "win_rate_pct": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0,
            "max_drawdown_pct": 0.0, "ending_balance": initial_balance,
            "trades_per_day": 0.0,
            "average_cost_fraction_of_stop": 0.0,
            "break_even_win_rate": {"1R": 0.0, "1.5R": 0.0, "2R": 0.0},
            "sharpe": {"status": "unavailable", "value": None, "reason": "empty trades"},
        }
    balance = float(initial_balance)
    equity = [balance]
    gross_profit = gross_loss = 0.0
    for trade in trades:
        pnl_cash = trade.pnl_r * balance * risk_per_trade * getattr(trade, "risk_multiplier", 1.0)
        balance += pnl_cash
        equity.append(balance)
        if pnl_cash >= 0:
            gross_profit += pnl_cash
        else:
            gross_loss += abs(pnl_cash)
    wins = sum(t.pnl_pips > 0 for t in trades)
    try:
        first = pd.Timestamp(trades[0].entry_time)
        last = pd.Timestamp(trades[-1].exit_time)
        calendar_days = max(1.0, (last - first).total_seconds() / 86400.0)
        trades_per_day = len(trades) / calendar_days
    except Exception:
        trades_per_day = 0.0
    average_cost_fraction = float(np.mean([getattr(t, "cost_fraction_of_stop", 0.0) for t in trades]))
    average_cost_in_r = average_cost_fraction
    sharpe = sharpe_status([float(trade.pnl_r) for trade in trades])
    return {
        "trades": len(trades),
        "net_pips": round(sum(t.pnl_pips for t in trades), 4),
        "net_return_pct": round((balance / initial_balance - 1) * 100, 4),
        "win_rate_pct": round(wins / len(trades) * 100, 2),
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else (float("inf") if gross_profit else 0.0),
        "expectancy_r": round(sum(t.pnl_r for t in trades) / len(trades), 6),
        "max_drawdown_pct": round(_max_drawdown(equity), 4),
        "ending_balance": round(balance, 2),
        "trades_per_day": round(trades_per_day, 4),
        "average_cost_fraction_of_stop": round(average_cost_fraction, 6),
        "break_even_win_rate": {
            "1R": round(break_even_win_rate(1.0, average_cost_in_r), 6),
            "1.5R": round(break_even_win_rate(1.5, average_cost_in_r), 6),
            "2R": round(break_even_win_rate(2.0, average_cost_in_r), 6),
        },
        "sharpe": sharpe,
    }


def risk_multiplier_for_drawdown(drawdown_pct: float, config: Dict[str, Any]) -> float:
    """Return the risk multiplier for current peak-to-equity drawdown."""
    if not config.get("enable_drawdown_sizing", True):
        return 1.0
    multiplier = 1.0
    for threshold, step_multiplier in sorted(
        config.get("drawdown_risk_steps", []), key=lambda item: item[0]
    ):
        if drawdown_pct >= float(threshold):
            multiplier = min(multiplier, float(step_multiplier))
    return max(float(config.get("drawdown_risk_floor", 0.25)), multiplier)


def simulate_trades(
    test: pd.DataFrame,
    predictions: np.ndarray,
    confidences: np.ndarray,
    config: Dict[str, Any],
    symbol: str,
) -> List[Trade]:
    """Simulate one position at a time with the live-style exit manager.

    Entry fills at the next bar open with spread and slippage. The exit logic
    mirrors the live bot: ATR stop and target, partial close at
    ``partial_close_atr``, and a trailing stop that activates at
    ``trailing_sl_activation_atr`` and trails by ``trailing_sl_distance_atr``
    (never below entry). If a bar touches both the stop and a favourable
    level, the stop wins (conservative ordering). Stop and trailing exits
    include adverse spread and slippage, so losses are never optimistic.
    The last bar closes any open position at its close price.
    """
    pip = _pip_size(symbol, config.get("pip_size"))
    spread = float(config["spread_cost_pips_estimate"]) * pip
    slippage = float(config.get("slippage_pips", 0.0)) * pip
    fill_mode = str(config.get("fill_mode", "conservative")).lower()
    cost_model = CostModel(
        spread_pips=float(config["spread_cost_pips_estimate"]),
        slippage_pips=float(config.get("slippage_pips", 0.0)),
        rollover_spread_multiplier=float(config.get("rollover_spread_multiplier", 2.0)),
        spread_widening_pips=float(config.get("quiet_session_spread_pips", 0.0)),
        commission_pips_round_trip=float(config.get("commission_pips_round_trip", 0.0)),
        swap_long_pips_per_day=float(config.get("swap_long_pips_per_day", 0.0)),
        swap_short_pips_per_day=float(config.get("swap_short_pips_per_day", 0.0)),
        pip_size=pip,
    )
    min_conf = float(config["min_confidence"])
    half_spread = spread / 2.0
    entry_cost = half_spread + slippage
    exit_cost = half_spread + slippage

    enable_partial = bool(config.get("enable_partial_close", True))
    partial_ratio = float(config.get("partial_close_ratio", 0.5))
    partial_atr = float(config.get("partial_close_atr", 1.5))
    enable_trailing = bool(config.get("enable_trailing_sl", True))
    trail_activation_atr = float(config.get("trailing_sl_activation_atr", 1.0))
    trail_distance_atr = float(config.get("trailing_sl_distance_atr", 1.0))
    time_stop_bars = max(0, int(config.get("time_stop_bars", 0)))

    trades: List[Trade] = []
    equity = float(config.get("initial_balance", 10_000.0))
    peak_equity = equity
    i = 0
    while i < len(test) - 1:
        pred, conf = int(predictions[i]), float(confidences[i])
        if pred == 1 or conf < min_conf:
            i += 1
            continue
        direction = "BUY" if pred == 2 else "SELL"
        signal = test.iloc[i]
        if not regime_allows_entry(signal, direction, conf, config):
            i += 1
            continue
        if not regime_filter_allows(signal, config):
            i += 1
            continue
        if config.get("enable_spread_gate", False):
            base_spread = float(config["spread_cost_pips_estimate"]) * pip
            expected_move = float(signal["atr"]) * float(signal["close"]) * float(config["atr_tp_multiplier"])
            if not spread_gate_allows(base_spread, expected_move, config):
                i += 1
                continue
        if config.get("enable_rollover_blackout", False):
            signal_ts = pd.Timestamp(signal["time"])
            if signal_ts.hour in (21, 22, 23, 0):
                i += 1
                continue
        if config.get("enable_news_blackout", False) and not news_blackout_allows(config):
            i += 1
            continue
        if config.get("enable_session_filter", False):
            signal_ts = pd.Timestamp(signal["time"])
            broker_hour = int(broker_time(signal_ts, str(config.get("broker_timezone", "UTC"))).hour)
            allowed = config.get("session_windows", [])
            if allowed and not any(int(start) <= broker_hour < int(end) for start, end in allowed):
                i += 1
                continue
        drawdown = max(0.0, (peak_equity - equity) / peak_equity) if peak_equity > 0 else 0.0
        risk_multiplier = risk_multiplier_for_drawdown(drawdown, config)
        latency = max(0, int(config.get("entry_latency_bars", 0)))
        entry_idx = i + 1 + latency
        if entry_idx >= len(test):
            i += 1
            continue
        entry_bar = test.iloc[entry_idx]
        # feature_pipeline stores ATR as a fraction of price; live uses absolute ATR.
        atr = float(signal["atr"]) * float(signal["close"])
        if not math.isfinite(atr) or atr <= 0:
            i += 1
            continue
        is_buy = direction == "BUY"
        raw_entry = float(entry_bar["open"])
        if "ask" in entry_bar and "bid" in entry_bar:
            entry = float(entry_bar["ask"]) if is_buy else float(entry_bar["bid"])
            entry_spread = max(float(entry_bar["ask"]) - float(entry_bar["bid"]), 0.0)
        else:
            entry_ts = pd.Timestamp(entry_bar["time"])
            hour = entry_ts.hour if hasattr(entry_ts, "hour") else 12
            rollover = hour in (21, 22, 23)
            quiet = hour < 7
            entry_spread = cost_model.effective_spread_pips(rollover, quiet) * pip
            entry = cost_model.fill_entry(
                raw_entry,
                direction,
                rollover=rollover,
                quiet_session=quiet,
                fill_mode=fill_mode,
            )
        module_stop = float(signal.get("module_stop_distance", np.nan))
        module_target = float(signal.get("module_target_distance", np.nan))
        sl_dist = module_stop if math.isfinite(module_stop) and module_stop > 0 else atr * float(config["atr_sl_multiplier"])
        tp_dist = module_target if math.isfinite(module_target) and module_target > 0 else atr * float(config["atr_tp_multiplier"])
        stop = entry - sl_dist if is_buy else entry + sl_dist
        initial_stop = stop
        target = entry + tp_dist if is_buy else entry - tp_dist
        partial_dist = atr * partial_atr
        trail_activation = atr * trail_activation_atr
        trail_distance = atr * trail_distance_atr

        eps = 1e-12
        partial_fraction = 0.0
        partial_price = 0.0
        exit_idx = None
        exit_price = None
        exit_reason = None
        for j in range(entry_idx, len(test)):
            bar = test.iloc[j]
            high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
            bar_ts = pd.Timestamp(bar["time"])
            rollover = bar_ts.hour in (21, 22, 23)
            spread_for_bar = cost_model.effective_spread_pips(rollover=rollover) * pip
            quoted_side = low if is_buy else high
            stop_hit = is_stop_triggered(direction, stop, quoted_side, spread_for_bar)
            if stop_hit:
                exit_idx = j
                gap_fill = None
                exit_price = cost_model.fill_stop(stop, direction, rollover=rollover, gap_fill=gap_fill)
                if abs(stop - initial_stop) <= 1e-12:
                    exit_reason = "stop"
                elif abs(stop - entry) <= 1e-9:
                    exit_reason = "breakeven"
                else:
                    exit_reason = "trail"
                break
            # Partial close once, at the trigger distance from entry.
            if enable_partial and partial_fraction == 0.0 and 0.0 < partial_ratio < 1.0:
                trigger = entry + partial_dist if is_buy else entry - partial_dist
                reached = high >= trigger - eps if is_buy else low <= trigger + eps
                if reached:
                    partial_fraction = partial_ratio
                    partial_price = cost_model.fill_target(trigger, direction, rollover=rollover)
            # Trailing stop update from this bar's favourable extreme.
            if enable_trailing:
                if is_buy and high - entry >= trail_activation - eps:
                    proposed = high - trail_distance
                    if proposed > stop:
                        stop = max(proposed, entry)
                elif not is_buy and entry - low >= trail_activation - eps:
                    proposed = low + trail_distance
                    if proposed < stop:
                        stop = min(proposed, entry)
            # Target check runs after partial/trailing bookkeeping.
            target_hit = high >= target - eps if is_buy else low <= target + eps
            if target_hit:
                exit_idx = j
                exit_price = cost_model.fill_target(target, direction, rollover=rollover)
                exit_reason = "target"
                break
            if time_stop_bars > 0 and j - entry_idx >= time_stop_bars - 1:
                exit_idx = j
                exit_price = cost_model.fill_target(close, direction, rollover=rollover)
                exit_reason = "time_stop"
                break
        if exit_idx is None:
            exit_idx = len(test) - 1
            last_close = float(test.iloc[exit_idx]["close"])
            bar_ts = pd.Timestamp(test.iloc[exit_idx]["time"])
            rollover = bar_ts.hour in (21, 22, 23)
            exit_price = cost_model.fill_target(last_close, direction, rollover=rollover)
            exit_reason = "end_of_data"

        remainder = 1.0 - partial_fraction
        if is_buy:
            partial_leg = partial_price - entry
            final_leg = exit_price - entry
        else:
            partial_leg = entry - partial_price
            final_leg = entry - exit_price
        total_pnl_price = partial_fraction * partial_leg + remainder * final_leg
        entry_ts = pd.Timestamp(test.iloc[entry_idx]["time"])
        exit_ts = pd.Timestamp(test.iloc[exit_idx]["time"])
        hold_days = max(0.0, (exit_ts - entry_ts).total_seconds() / 86400.0)
        charge = swap_charge(
            entry_time=str(entry_ts),
            exit_time=str(exit_ts),
            direction=direction,
            long_swap_pips=float(config.get("swap_long_pips_per_day", 0.0) or 0.0),
            short_swap_pips=float(config.get("swap_short_pips_per_day", 0.0) or 0.0),
            pip_size=pip,
            broker_timezone=str(config.get("broker_timezone", "UTC")),
        )
        swap_price = float(charge["swap_price"])
        commission_price = cost_model.commission_round_trip_price()
        spread_cost_price = entry_spread + cost_model.spread_price
        round_trip_cost_price = spread_cost_price + commission_price + abs(swap_price)
        total_pnl_price -= round_trip_cost_price
        pnl_pips = total_pnl_price / pip
        pnl_r = total_pnl_price / sl_dist if sl_dist else 0.0
        cost_pips = round_trip_cost_price / pip
        cost_fraction = cost_fraction_of_stop(round_trip_cost_price, sl_dist)
        trades.append(Trade(
            entry_time=str(test.iloc[entry_idx]["time"]), exit_time=str(test.iloc[exit_idx]["time"]),
            direction=direction, entry=round(entry, 8), exit=round(exit_price, 8),
            stop=round(stop, 8), target=round(target, 8), pnl_pips=round(pnl_pips, 4),
            pnl_r=round(pnl_r, 6), exit_reason=exit_reason, confidence=round(conf, 6),
            risk_multiplier=round(risk_multiplier, 6),
            partial_price=round(partial_price, 8), partial_fraction=round(partial_fraction, 6),
            cost_pips=round(cost_pips, 4),
            cost_fraction_of_stop=round(cost_fraction, 6),
            spread_pips=round((entry_spread + cost_model.spread_price) / pip, 4),
            slippage_pips=round((2.0 * slippage) / pip, 4),
            commission_pips=round(commission_price / pip, 4),
            swap_pips=round(swap_price / pip, 4),
        ))
        equity += pnl_r * equity * float(config.get("risk_per_trade", 0.01)) * risk_multiplier
        peak_equity = max(peak_equity, equity)
        i = exit_idx + 1
    return trades


def _prepare_htf(htf_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Normalize an explicit higher-timeframe OHLCV table (no 250-bar minimum)."""
    if htf_df is None:
        return None
    htf = htf_df.copy()
    if "tick_volume" not in htf.columns:
        htf["tick_volume"] = 0.0
    if pd.api.types.is_numeric_dtype(htf["time"]):
        htf["time"] = pd.to_datetime(htf["time"], unit="s", utc=True)
    else:
        htf["time"] = pd.to_datetime(htf["time"], utc=True)
    for col in ["open", "high", "low", "close", "tick_volume"]:
        htf[col] = pd.to_numeric(htf[col], errors="coerce")
    htf = htf.dropna(subset=["time", "open", "high", "low", "close"])
    return htf.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def _prepare_work(df: pd.DataFrame, symbol: str, cfg: Dict[str, Any],
                  htf_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, List[str]]:
    raw = normalize_ohlcv(df)
    work = create_features(
        raw, cfg["timeframe"], cfg["mtf_confirmation_timeframe"],
        config=cfg, htf_df=_prepare_htf(htf_df),
    )
    work = add_regime_columns(work)
    work = add_context_features(work, owned_data={symbol: work})
    work["target"] = create_target(
        work, int(cfg["horizon"]), None,
        float(cfg["label_atr_multiplier"]), float(cfg["spread_cost_pips_estimate"]),
        symbol, cfg.get("pip_size"),
    )
    model_features = feature_names(cfg["timeframe"])
    context_features = cfg.get("context_features")
    if context_features is not None:
        allowed = set(context_features)
        model_features = [name for name in model_features if name not in {"htf_trend", "htf_ema_gap", "htf_return"} or name in allowed]
        for name in ("currency_strength", "usd_index_proxy", "cross_asset_correlation"):
            if name in allowed:
                model_features.append(name)
    work = work.dropna(subset=model_features + ["target"]).reset_index(drop=True)
    return work, model_features


def _iter_walk_forward_folds(work: pd.DataFrame, model_features: List[str], cfg: Dict[str, Any]):
    """Yield (fold_number, train, test, predictions, probabilities, macro_f1)."""
    n = len(work)
    folds = max(1, int(cfg["walk_forward_folds"]))
    test_size = int(cfg["walk_forward_test_size"] or max(1, n // (folds + 1)))
    min_train = int(cfg["walk_forward_min_train_size"] or max(100, n - test_size * folds))
    if min_train + test_size > n:
        raise ValueError(f"Not enough rows ({n}) for min_train={min_train} and test_size={test_size}")
    purge_cfg = cfg.get("walk_forward_purge_bars")
    purge = int(cfg["horizon"] if purge_cfg is None else purge_cfg)
    embargo = int(cfg.get("walk_forward_embargo_bars", 0))
    gap = max(0, purge) + max(0, embargo)
    for fold in range(folds):
        test_start = min_train + fold * test_size
        test_end = min(n, test_start + test_size)
        train_end = test_start - gap   # purge + embargo bars between train and test
        if train_end < 1:
            continue
        train = work.iloc[:train_end]
        test = work.iloc[test_start:test_end]
        if len(test) == 0 or train["target"].nunique() < 2:
            continue
        model = _fit_model(train[model_features], train["target"], bool(cfg["enable_ensemble"]))
        pred, probs = _predict(model, test[model_features])
        f1 = float(f1_score(test["target"], pred, labels=[0, 1, 2], average="macro", zero_division=0))
        yield fold + 1, train, test, pred, probs, f1


def run_walk_forward(df: pd.DataFrame, symbol: str = "EURUSD",
                     config: Optional[Dict[str, Any]] = None,
                     htf_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    cfg = _resolve_config(config)
    work, model_features = _prepare_work(df, symbol, cfg, htf_df)
    n = len(work)
    fold_results: List[FoldResult] = []
    all_trades: List[Trade] = []
    f1s: List[float] = []
    initial_balance = float(cfg["initial_balance"])
    for fold_num, train, test, pred, probs, f1 in _iter_walk_forward_folds(work, model_features, cfg):
        trades = simulate_trades(test, pred, np.max(probs, axis=1), cfg, symbol)
        metrics = _trade_metrics(trades, initial_balance, float(cfg["risk_per_trade"]))
        fold_results.append(FoldResult(
            fold=fold_num,
            train_start=str(train.iloc[0]["time"]), train_end=str(train.iloc[-1]["time"]),
            test_start=str(test.iloc[0]["time"]), test_end=str(test.iloc[-1]["time"]),
            train_rows=len(train), test_rows=len(test), macro_f1=round(f1, 6), **metrics,
        ))
        f1s.append(f1)
        all_trades.extend(trades)

    aggregate = _trade_metrics(all_trades, initial_balance, float(cfg["risk_per_trade"]))
    return {
        "symbol": symbol,
        "rows_evaluated": n,
        "config": cfg,
        "folds": [asdict(f) for f in fold_results],
        "aggregate": {**aggregate, "mean_macro_f1": round(float(np.mean(f1s)), 6) if f1s else 0.0},
        "trades": [asdict(t) for t in all_trades],
    }


def evaluate_strategy_modules(df: pd.DataFrame, symbol: str = "EURUSD",
                              config: Optional[Dict[str, Any]] = None,
                              htf_df: Optional[pd.DataFrame] = None,
                              cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0),
                              module_names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Evaluate canonical modules alone through the existing walk-forward folds."""
    from strategy_modules import available_modules, run_module

    cfg = _resolve_config(config)
    cfg["strategy_module_evaluation"] = True
    work, model_features = _prepare_work(df, symbol, cfg, htf_df)
    names = list(module_names or available_modules())
    multipliers = [float(m) for m in cost_multipliers]
    modules_report: Dict[str, Any] = {}
    for name in names:
        module_output = run_module(name, work)
        module_work = work.copy()
        module_work["module_direction"] = module_output["direction"].to_numpy()
        module_work["module_stop_distance"] = module_output["stop_distance"].to_numpy()
        module_work["module_target_distance"] = module_output["target_distance"].to_numpy()
        levels: Dict[str, Any] = {}
        for m in multipliers:
            label = _cost_label(m)
            levels[label] = {"aggregate": {}, "folds": []}
        folds_for_level = {label: [] for label in levels}
        fold_count = 0
        for fold_num, train, test, pred, probs, f1 in _iter_walk_forward_folds(module_work, model_features, cfg):
            fold_count += 1
            test_module = test[["module_direction", "module_stop_distance", "module_target_distance"]]
            directions = test_module["module_direction"].to_numpy(dtype=int)
            predictions = np.where(directions > 0, 2, np.where(directions < 0, 0, 1))
            confidence = np.ones(len(test))
            test_with_modules = test.copy()
            test_with_modules["module_stop_distance"] = test_module["module_stop_distance"].to_numpy()
            test_with_modules["module_target_distance"] = test_module["module_target_distance"].to_numpy()
            for m in multipliers:
                label = _cost_label(m)
                mcfg = dict(cfg)
                mcfg["spread_cost_pips_estimate"] = float(cfg["spread_cost_pips_estimate"]) * m
                mcfg["slippage_pips"] = float(cfg.get("slippage_pips", 0.0)) * m
                mcfg["strategy_module_evaluation"] = True
                trades = simulate_trades(test_with_modules, predictions, confidence, mcfg, symbol)
                metrics = _trade_metrics(trades, float(cfg["initial_balance"]), float(cfg["risk_per_trade"]))
                folds_for_level[label].extend(trades)
                levels[label]["folds"].append({
                    "fold": fold_num,
                    "trades": metrics["trades"],
                    "profit_factor": metrics["profit_factor"],
                    "expectancy_r": metrics["expectancy_r"],
                    "win_rate_pct": metrics["win_rate_pct"],
                    "break_even_win_rate": metrics["break_even_win_rate"],
                })
        for label in levels:
            levels[label]["aggregate"] = _trade_metrics(
                folds_for_level[label], float(cfg["initial_balance"]), float(cfg["risk_per_trade"])
            )
        modules_report[name] = {"fold_count": fold_count, "levels": levels}
    return {
        "symbol": symbol,
        "variants_tested": len(names),
        "modules": modules_report,
    }


def _cost_label(multiplier: float) -> str:
    return f"{float(multiplier):g}x"


def evaluate_context_ablation(df: pd.DataFrame, symbol: str = "EURUSD",
                              config: Optional[Dict[str, Any]] = None,
                              htf_df: Optional[pd.DataFrame] = None,
                              cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0)) -> Dict[str, Any]:
    """Compare context features by removing or retaining them independently."""
    cfg = _resolve_config(config)
    variants = {
        "baseline_no_context": [],
        "htf_trend_only": ["htf_trend"],
        "htf_gap_only": ["htf_ema_gap"],
        "htf_return_only": ["htf_return"],
        "currency_strength": ["currency_strength"],
        "usd_index_proxy": ["usd_index_proxy"],
        "all_context": [
            "htf_trend", "htf_ema_gap", "htf_return",
            "currency_strength", "usd_index_proxy",
        ],
    }
    report: Dict[str, Any] = {"symbol": symbol, "variants_tested": len(variants), "variants": {}}
    for name, features in variants.items():
        variant_cfg = dict(cfg)
        variant_cfg["context_features"] = features
        result = run_cost_stress(
            df, symbol, variant_cfg,
            cost_multipliers=cost_multipliers,
            htf_df=htf_df,
        )
        kept = set(features)
        for feature in ("currency_strength", "usd_index_proxy"):
            if feature in kept:
                result["features"] = sorted(kept)
        report["variants"][name] = {
            "features": sorted(kept),
            "levels": result["levels"],
        }
    return report


def evaluate_ai_ablation(df: pd.DataFrame, symbol: str = "EURUSD",
                         config: Optional[Dict[str, Any]] = None,
                         htf_df: Optional[pd.DataFrame] = None,
                         cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0)) -> Dict[str, Any]:
    """Compare strategy alone against the strategy plus AI confirmation."""
    from model_labels import ai_filter_ablation

    base = _resolve_config(config)
    strategy_only = dict(base)
    strategy_only["require_ai_confirmation"] = False
    with_ai = dict(base)
    with_ai["require_ai_confirmation"] = True
    only = run_cost_stress(df, symbol, strategy_only, cost_multipliers, htf_df)
    ai = run_cost_stress(df, symbol, with_ai, cost_multipliers, htf_df)
    variants = {}
    for label in (only["cost_multipliers"] if "cost_multipliers" in only else (1.0, 2.0, 3.0)):
        key = _cost_label(float(label))
        only_agg = only["levels"][key]["aggregate"]
        ai_agg = ai["levels"][key]["aggregate"]
        variants[key] = ai_filter_ablation(
            {"trades": only_agg["trades"], "expectancy_r": only_agg["expectancy_r"]},
            {"trades": ai_agg["trades"], "expectancy_r": ai_agg["expectancy_r"]},
        )
    return {
        "symbol": symbol,
        "strategy_only": only,
        "strategy_plus_ai": ai,
        "ablation": variants,
    }


def evaluate_exit_models(df: pd.DataFrame, symbol: str = "EURUSD",
                         config: Optional[Dict[str, Any]] = None,
                         htf_df: Optional[pd.DataFrame] = None,
                         cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0)) -> Dict[str, Any]:
    """Compare exit models under the same folds and cost multipliers."""
    from exit_models import exit_parameter_variants

    base = _resolve_config(config)
    models = {
        "fixed_rr": {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 2.0,
            "enable_partial_close": False,
            "enable_trailing_sl": False,
            "time_stop_bars": 12,
        },
        "atr_scaled": {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 3.0,
            "enable_partial_close": False,
            "enable_trailing_sl": False,
            "time_stop_bars": 12,
        },
        "time_stop": {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 3.0,
            "enable_partial_close": False,
            "enable_trailing_sl": False,
            "time_stop_bars": 12,
        },
        "partial_breakeven": {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 2.0,
            "enable_partial_close": True,
            "partial_close_ratio": 0.5,
            "partial_close_atr": 1.5,
            "enable_trailing_sl": False,
            "time_stop_bars": 12,
        },
        "trailing": {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 3.0,
            "enable_partial_close": False,
            "enable_trailing_sl": True,
            "trailing_sl_activation_atr": 1.0,
            "trailing_sl_distance_atr": 1.0,
            "time_stop_bars": 12,
        },
        "channel_exit": {
            "atr_sl_multiplier": 2.0,
            "atr_tp_multiplier": 10.0,
            "enable_partial_close": False,
            "enable_trailing_sl": False,
            "channel_exit_window": 10,
            "time_stop_bars": 0,
        },
    }
    report = {"symbol": symbol, "models": {}, "variants_tested": 0}
    for name, overrides in models.items():
        cfg = dict(base)
        cfg.update(overrides)
        result = run_cost_stress(
            df, symbol, cfg,
            cost_multipliers=cost_multipliers,
            htf_df=htf_df,
        )
        sensitivity = {}
        variants = exit_parameter_variants(overrides)
        for variant_name, variant_overrides in variants.items():
            if variant_name == "base":
                continue
            variant_cfg = dict(cfg)
            variant_cfg.update(variant_overrides)
            variant = run_cost_stress(
                df, symbol, variant_cfg,
                cost_multipliers=cost_multipliers,
                htf_df=htf_df,
            )
            sensitivity[variant_name] = {
                level: level_report["aggregate"]
                for level, level_report in variant["levels"].items()
            }
        report["models"][name] = {
            "base": result["levels"],
            "sensitivity": sensitivity,
        }
        report["variants_tested"] += 3
    return report


def evaluate_robustness(df: pd.DataFrame, symbol: str = "EURUSD",
                        config: Optional[Dict[str, Any]] = None,
                        htf_df: Optional[pd.DataFrame] = None,
                        cost_multiplier: float = 2.0,
                        simulations: int = 1000) -> Dict[str, Any]:
    """Parameter surface plus trade-order and cost resampling."""
    from robustness import monte_carlo_trade_resampling, parameter_surface, stable_across_surface

    base = _resolve_config(config)
    surface = parameter_surface(
        base={"atr_sl": float(base["atr_sl_multiplier"]),
              "atr_tp": float(base["atr_tp_multiplier"])},
        steps={
            "atr_sl": (
                0.8 * float(base["atr_sl_multiplier"]),
                float(base["atr_sl_multiplier"]),
                1.2 * float(base["atr_sl_multiplier"]),
            ),
            "atr_tp": (
                0.8 * float(base["atr_tp_multiplier"]),
                float(base["atr_tp_multiplier"]),
                1.2 * float(base["atr_tp_multiplier"]),
            ),
        },
    )
    surface_results = []
    trade_returns = []
    for row in surface:
        cfg = dict(base)
        cfg["atr_sl_multiplier"] = row["atr_sl"]
        cfg["atr_tp_multiplier"] = row["atr_tp"]
        result = run_cost_stress(
            df, symbol, cfg,
            cost_multipliers=(cost_multiplier,),
            htf_df=htf_df,
        )
        label = _cost_label(cost_multiplier)
        aggregate = result["levels"][label]["aggregate"]
        row_result = dict(row)
        row_result["expectancy_r"] = aggregate["expectancy_r"]
        row_result["profit_factor"] = aggregate["profit_factor"]
        row_result["max_drawdown_pct"] = aggregate["max_drawdown_pct"]
        surface_results.append(row_result)
        for trade in result["trades_by_cost"].get(label, []):
            trade_returns.append(trade["pnl_r"])
    monte_carlo = monte_carlo_trade_resampling(
        trade_returns,
        simulations=simulations,
        ruin_fraction=float(base.get("monte_carlo_ruin_fraction", 0.20)),
        seed=int(base.get("monte_carlo_seed", 42)),
        cost_multipliers=(1.0, 2.0, 3.0),
    )
    return {
        "symbol": symbol,
        "cost_multiplier": cost_multiplier,
        "parameter_surface": surface_results,
        "stable_across_surface": stable_across_surface(surface_results),
        "monte_carlo": monte_carlo,
    }


def run_cost_stress(df: pd.DataFrame, symbol: str = "EURUSD",
                    config: Optional[Dict[str, Any]] = None,
                    cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0),
                    htf_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Train each walk-forward fold once, then simulate at several cost levels.

    Each multiplier scales the execution spread and slippage together
    (1x = base config, 2x = double, 3x = triple). The model and fold splits
    stay the same across levels, so the difference comes only from costs.
    """
    cfg = _resolve_config(config)
    multipliers = [float(m) for m in cost_multipliers]
    work, model_features = _prepare_work(df, symbol, cfg, htf_df)
    n = len(work)
    initial_balance = float(cfg["initial_balance"])
    risk = float(cfg["risk_per_trade"])
    levels: Dict[str, Dict[str, Any]] = {}
    for m in multipliers:
        mcfg = dict(cfg)
        mcfg["spread_cost_pips_estimate"] = float(cfg["spread_cost_pips_estimate"]) * m
        mcfg["slippage_pips"] = float(cfg.get("slippage_pips", 0.0)) * m
        levels[_cost_label(m)] = {
            "multiplier": m,
            "effective_costs": {
                "spread_cost_pips_estimate": round(mcfg["spread_cost_pips_estimate"], 6),
                "slippage_pips": round(mcfg["slippage_pips"], 6),
            },
            "aggregate": {},
            "folds": [],
        }
    trades_by_level: Dict[str, List[Trade]] = {label: [] for label in levels}
    f1s: List[float] = []
    for fold_num, train, test, pred, probs, f1 in _iter_walk_forward_folds(work, model_features, cfg):
        f1s.append(f1)
        conf = np.max(probs, axis=1)
        for m in multipliers:
            label = _cost_label(m)
            mcfg = dict(cfg)
            mcfg["spread_cost_pips_estimate"] = float(cfg["spread_cost_pips_estimate"]) * m
            mcfg["slippage_pips"] = float(cfg.get("slippage_pips", 0.0)) * m
            trades = simulate_trades(test, pred, conf, mcfg, symbol)
            metrics = _trade_metrics(trades, initial_balance, risk)
            levels[label]["folds"].append(asdict(FoldResult(
                fold=fold_num,
                train_start=str(train.iloc[0]["time"]), train_end=str(train.iloc[-1]["time"]),
                test_start=str(test.iloc[0]["time"]), test_end=str(test.iloc[-1]["time"]),
                train_rows=len(train), test_rows=len(test), macro_f1=round(f1, 6), **metrics,
            )))
            trades_by_level[label].extend(trades)
    mean_f1 = round(float(np.mean(f1s)), 6) if f1s else 0.0
    for label in levels:
        aggregate = _trade_metrics(trades_by_level[label], initial_balance, risk)
        levels[label]["aggregate"] = {**aggregate, "mean_macro_f1": mean_f1}
    return {
        "symbol": symbol,
        "rows_evaluated": n,
        "config": cfg,
        "base_costs": {
            "spread_cost_pips_estimate": float(cfg["spread_cost_pips_estimate"]),
            "slippage_pips": float(cfg.get("slippage_pips", 0.0)),
        },
        "cost_multipliers": multipliers,
        "levels": levels,
        "trades_by_cost": {label: [asdict(t) for t in trades] for label, trades in trades_by_level.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a cost-aware expanding walk-forward MT5 bot backtest")
    parser.add_argument("--csv", required=True, help="OHLCV CSV exported from MT5")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--output", default="backtest_report.json")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--spread-pips", type=float, default=None)
    parser.add_argument("--slippage-pips", type=float, default=None)
    parser.add_argument("--min-confidence", type=float, default=None)
    args = parser.parse_args()
    cfg: Dict[str, Any] = {}
    if args.folds is not None:
        cfg["walk_forward_folds"] = args.folds
    if args.spread_pips is not None:
        cfg["spread_cost_pips_estimate"] = args.spread_pips
    if args.slippage_pips is not None:
        cfg["slippage_pips"] = args.slippage_pips
    if args.min_confidence is not None:
        cfg["min_confidence"] = args.min_confidence
    report = run_walk_forward(load_ohlcv_csv(args.csv), args.symbol, cfg)
    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": report["aggregate"], "folds": len(report["folds"]), "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
