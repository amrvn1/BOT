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
    "atr_sl_multiplier": 1.5,
    "atr_tp_multiplier": 3.0,
    "enable_partial_close": True,
    "partial_close_ratio": 0.5,
    "partial_close_atr": 1.5,
    "enable_trailing_sl": True,
    "trailing_sl_activation_atr": 1.0,
    "trailing_sl_distance_atr": 1.0,
    "min_confidence": 0.55,
    "walk_forward_folds": 5,
    "walk_forward_test_size": None,
    "walk_forward_min_train_size": None,
    "walk_forward_purge_bars": None,
    "walk_forward_embargo_bars": 5,
    "enable_ensemble": True,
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
    out = out.dropna(subset=["time", "open", "high", "low", "close"])
    out = out.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if len(out) < 250:
        raise ValueError("At least 250 chronological bars are required for walk-forward testing")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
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
    return {
        "trades": len(trades),
        "net_pips": round(sum(t.pnl_pips for t in trades), 4),
        "net_return_pct": round((balance / initial_balance - 1) * 100, 4),
        "win_rate_pct": round(wins / len(trades) * 100, 2),
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else (float("inf") if gross_profit else 0.0),
        "expectancy_r": round(sum(t.pnl_r for t in trades) / len(trades), 6),
        "max_drawdown_pct": round(_max_drawdown(equity), 4),
        "ending_balance": round(balance, 2),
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
        drawdown = max(0.0, (peak_equity - equity) / peak_equity) if peak_equity > 0 else 0.0
        risk_multiplier = risk_multiplier_for_drawdown(drawdown, config)
        entry_idx = i + 1
        entry_bar = test.iloc[entry_idx]
        # feature_pipeline stores ATR as a fraction of price; live uses absolute ATR.
        atr = float(signal["atr"]) * float(signal["close"])
        if not math.isfinite(atr) or atr <= 0:
            i += 1
            continue
        is_buy = direction == "BUY"
        raw_entry = float(entry_bar["open"])
        entry = raw_entry + entry_cost if is_buy else raw_entry - entry_cost
        sl_dist = atr * float(config["atr_sl_multiplier"])
        tp_dist = atr * float(config["atr_tp_multiplier"])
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
            stop_hit = low <= stop + eps if is_buy else high >= stop - eps
            if stop_hit:
                exit_idx = j
                exit_price = stop - exit_cost if is_buy else stop + exit_cost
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
                    partial_price = trigger - exit_cost if is_buy else trigger + exit_cost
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
                exit_price = target
                exit_reason = "target"
                break
        if exit_idx is None:
            exit_idx = len(test) - 1
            last_close = float(test.iloc[exit_idx]["close"])
            exit_price = last_close - exit_cost if is_buy else last_close + exit_cost
            exit_reason = "end_of_data"

        remainder = 1.0 - partial_fraction
        if is_buy:
            partial_leg = partial_price - entry
            final_leg = exit_price - entry
        else:
            partial_leg = entry - partial_price
            final_leg = entry - exit_price
        total_pnl_price = partial_fraction * partial_leg + remainder * final_leg
        pnl_pips = total_pnl_price / pip
        pnl_r = total_pnl_price / sl_dist if sl_dist else 0.0
        trades.append(Trade(
            entry_time=str(test.iloc[entry_idx]["time"]), exit_time=str(test.iloc[exit_idx]["time"]),
            direction=direction, entry=round(entry, 8), exit=round(exit_price, 8),
            stop=round(stop, 8), target=round(target, 8), pnl_pips=round(pnl_pips, 4),
            pnl_r=round(pnl_r, 6), exit_reason=exit_reason, confidence=round(conf, 6),
            risk_multiplier=round(risk_multiplier, 6),
            partial_price=round(partial_price, 8), partial_fraction=round(partial_fraction, 6),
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
    work["target"] = create_target(
        work, int(cfg["horizon"]), None,
        float(cfg["label_atr_multiplier"]), float(cfg["spread_cost_pips_estimate"]),
        symbol, cfg.get("pip_size"),
    )
    model_features = feature_names(cfg["timeframe"])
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


def _cost_label(multiplier: float) -> str:
    return f"{float(multiplier):g}x"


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
