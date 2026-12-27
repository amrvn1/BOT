"""Triple-barrier labels, probability calibration, and model ablation helpers."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


def triple_barrier_labels(df: pd.DataFrame, stop_distance: float,
                          target_distance: float, horizon_bars: int,
                          direction: int = 1,
                          channel_exit: Iterable[float] | None = None) -> pd.Series:
    """Label with stop, target, and time barriers using completed OHLCV only."""
    out = pd.Series(0, index=df.index, dtype="int64")
    stop_distance = float(stop_distance)
    target_distance = (
        float(target_distance) if np.isfinite(target_distance) else np.inf
    )
    channel = (
        np.asarray(list(channel_exit), dtype=float)
        if channel_exit is not None
        else np.full(len(df), np.nan, dtype=float)
    )
    if len(channel) != len(df):
        raise ValueError("channel_exit must match the dataframe row count")
    horizon = max(1, int(horizon_bars))
    side = 1 if int(direction) >= 0 else -1
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy()
    high = pd.to_numeric(df["high"], errors="coerce").to_numpy()
    low = pd.to_numeric(df["low"], errors="coerce").to_numpy()
    for i in range(len(df)):
        entry = close[i]
        stop = entry - stop_distance if side == 1 else entry + stop_distance
        target = entry + target_distance if side == 1 else entry - target_distance
        end = min(len(df), i + horizon + 1)
        label = 0
        for j in range(i + 1, end):
            if side == 1:
                stop_hit = low[j] <= stop
                target_hit = high[j] >= target
                channel_hit = (
                    np.isfinite(channel[j])
                    and (low[j] <= channel[j] or close[j] < channel[j])
                )
            else:
                stop_hit = high[j] >= stop
                target_hit = low[j] <= target
                channel_hit = (
                    np.isfinite(channel[j])
                    and (high[j] >= channel[j] or close[j] > channel[j])
                )
            if stop_hit:
                label = -1
                break
            if target_hit:
                label = 1
                break
            if channel_hit:
                label = -1
                break
        out.iloc[i] = label
    return out


def calibrate_probabilities(X: np.ndarray, y: np.ndarray,
                            method: str = "sigmoid") -> np.ndarray:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if len(X) < 20 or len(np.unique(y)) < 2:
        return np.full(len(X), 0.5 if len(X) else 0.0, dtype=float)
    base = LogisticRegression(max_iter=1000)
    model = CalibratedClassifierCV(base, method=method, cv=3)
    model.fit(X, y)
    probabilities = model.predict_proba(X)
    positive = 1 if 1 in model.classes_ else model.classes_[0]
    positive_idx = list(model.classes_).index(positive)
    return np.asarray(probabilities[:, positive_idx], dtype=float)


def choose_probability_threshold(y_true: Iterable[int],
                                probabilities: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    if len(y) == 0:
        return 0.5
    candidates = np.unique(np.clip(p, 0.0, 1.0))
    candidates = np.concatenate(([0.0], candidates, [1.0]))
    best_threshold = 0.5
    best_balanced_accuracy = -1.0
    for threshold in candidates:
        pred = (p >= threshold).astype(int)
        sensitivity = (
            np.mean(pred[y == 1] == 1) if np.any(y == 1) else 0.0
        )
        specificity = (
            np.mean(pred[y == 0] == 0) if np.any(y == 0) else 0.0
        )
        score = (float(sensitivity) + float(specificity)) / 2.0
        if score > best_balanced_accuracy:
            best_balanced_accuracy = score
            best_threshold = float(threshold)
    return best_threshold


def ai_filter_ablation(strategy_only: dict, strategy_plus_ai: dict) -> dict:
    strategy_exp = float(strategy_only.get("expectancy_r", 0.0))
    ai_exp = float(strategy_plus_ai.get("expectancy_r", 0.0))
    keep_ai = ai_exp > strategy_exp
    return {
        "keep_ai": keep_ai,
        "winner": "ai_filter" if keep_ai else "strategy",
        "strategy_expectancy_r": strategy_exp,
        "ai_expectancy_r": ai_exp,
    }


def promote_by_expectancy(current_expectancy: float,
                          candidate_expectancy: float) -> bool:
    return float(candidate_expectancy) > float(current_expectancy)
