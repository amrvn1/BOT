"""Scalp exit comparisons and ±20% parameter sensitivity."""

from __future__ import annotations

from typing import Dict


EXIT_MODES = (
    "fixed_rr",
    "atr_scaled",
    "time_stop",
    "partial_breakeven",
    "trailing",
    "channel_exit",
)


def exit_parameter_variants(base: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    variants: Dict[str, Dict[str, float]] = {"base": dict(base)}
    low = dict(base)
    high = dict(base)
    for key in ("atr_sl_multiplier", "atr_tp_multiplier", "time_stop_bars",
                "partial_close_atr", "trailing_sl_activation_atr",
                "trailing_sl_distance_atr"):
        if key not in base:
            continue
        low[key] = float(base[key]) * 0.8
        high[key] = float(base[key]) * 1.2
    variants["low"] = low
    variants["high"] = high
    return variants


def channel_window_variants(window: int) -> Dict[str, int]:
    value = max(1, int(window))
    return {
        "low": max(1, int(round(value * 0.8))),
        "base": value,
        "high": max(1, int(round(value * 1.2))),
    }
