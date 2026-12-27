"""Frozen final-holdout isolation and one-run guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable
import pandas as pd


def split_holdout(df: pd.DataFrame, fraction: float = 0.20):
    fraction = min(0.49, max(0.01, float(fraction)))
    work = df.copy().sort_values("time").reset_index(drop=True)
    holdout_rows = max(1, int(len(work) * fraction))
    train_end = len(work) - holdout_rows
    return work.iloc[:train_end].copy(), work.iloc[train_end:].copy()


class HoldoutRunner:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.marker = self.output_dir / "increment11_holdout_executed.json"

    def run(self, callback: Callable[[], dict]) -> dict:
        if self.marker.exists():
            return {
                "executed": False,
                "reason": "Holdout has already been executed",
                "existing": json.loads(self.marker.read_text(encoding="utf-8")),
            }
        result = callback()
        record = {"executed": True, "result": result}
        self.marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record


def holdout_gate(profit_factor: float, expectancy_r: float,
                 trades: int, positive_fold_ratio: float,
                 real_broker_data: bool) -> dict:
    reasons = []
    if not real_broker_data:
        reasons.append("Real broker data is required; synthetic data is not a valid final-holdout gate.")
    if profit_factor <= 1.20:
        reasons.append("Profit factor is not above 1.2 after 2x costs.")
    if expectancy_r <= 0:
        reasons.append("Expectancy is not positive.")
    if positive_fold_ratio <= 0.50:
        reasons.append("Positive expectancy was not achieved in a majority of folds.")
    if trades < 300:
        reasons.append("Headline result has fewer than several hundred trades.")
    return {
        "pass": len(reasons) == 0,
        "reasons": reasons,
    }
