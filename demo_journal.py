"""Per-trade demo-to-backtest journal helpers."""

from __future__ import annotations

from typing import Optional


def demo_journal_row(symbol: str, intended_entry: float,
                     filled_entry: Optional[float],
                     spread_entry: float, slippage: float,
                     rejection: Optional[str], latency_ms: int,
                     backtest_entry: float) -> dict:
    entry_drift = None
    if filled_entry is not None:
        entry_drift = float(filled_entry) - float(backtest_entry)
    return {
        "symbol": str(symbol),
        "intended_entry": float(intended_entry),
        "filled_entry": None if filled_entry is None else float(filled_entry),
        "backtest_entry": float(backtest_entry),
        "entry_drift": entry_drift,
        "spread_entry": float(spread_entry),
        "slippage": float(slippage),
        "rejection": rejection,
        "latency_ms": int(latency_ms),
    }


def compare_demo_to_backtest(demo: dict, backtest: dict) -> dict:
    demo_entry = demo.get("filled_entry")
    bt_entry = backtest.get("filled_entry")
    drift = (
        float(demo_entry) - float(bt_entry)
        if demo_entry is not None and bt_entry is not None
        else None
    )
    spread_drift = (
        float(demo.get("spread_entry", 0.0))
        - float(backtest.get("spread_entry", 0.0))
    )
    return {
        "symbol": demo.get("symbol", backtest.get("symbol")),
        "entry_drift": drift,
        "spread_drift_pips": spread_drift,
        "slippage_drift": (
            float(demo.get("slippage", 0.0))
            - float(backtest.get("slippage", 0.0))
        ),
        "rejection_demo": demo.get("rejection"),
        "rejection_backtest": backtest.get("rejection"),
    }
