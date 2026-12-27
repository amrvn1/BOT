"""Parameter surfaces and bootstrap/Monte Carlo trade resampling."""

from __future__ import annotations

from itertools import product
from typing import Iterable, Mapping, Sequence
import numpy as np


def parameter_surface(base: Mapping[str, float],
                      steps: Mapping[str, Sequence[float]]) -> list[dict]:
    names = list(steps)
    values = [list(steps[name]) for name in names]
    rows = []
    for combination in product(*values):
        row = dict(base)
        row.update({name: value for name, value in zip(names, combination)})
        rows.append(row)
    return sorted(rows, key=lambda r: tuple(r[name] for name in names))


def monte_carlo_trade_resampling(trade_returns: Iterable[float],
                                 simulations: int = 1000,
                                 ruin_fraction: float = 0.20,
                                 seed: int = 42,
                                 cost_multipliers: Iterable[float] = (1.0,)) -> dict:
    returns = np.asarray(list(trade_returns), dtype=float)
    if len(returns) == 0:
        return {
            "simulations": int(simulations),
            "drawdown_p50": 0.0,
            "drawdown_p95": 0.0,
            "drawdown_p99": 0.0,
            "risk_of_ruin": 0.0,
            "cost_multiplier_p50": 1.0,
            "cost_multiplier_p95": 1.0,
        }
    rng = np.random.default_rng(seed)
    drawdowns = []
    ruined = 0
    sampled_costs = []
    costs = np.asarray(list(cost_multipliers), dtype=float)
    for _ in range(max(1, int(simulations))):
        sampled = rng.choice(returns, size=len(returns), replace=True)
        sampled_cost = rng.choice(costs, size=len(sampled), replace=True)
        sampled_costs.extend(sampled_cost.tolist())
        equity = 1.0
        peak = 1.0
        max_drawdown = 0.0
        for pnl, cost_multiplier in zip(sampled, sampled_cost):
            cost_adjusted_pnl = float(pnl) / float(cost_multiplier)
            equity *= 1.0 + 0.01 * cost_adjusted_pnl
            peak = max(peak, equity)
            drawdown = (peak - equity) / peak
            max_drawdown = max(max_drawdown, drawdown)
            if drawdown >= ruin_fraction:
                ruined += 1
                break
        drawdowns.append(max_drawdown)
    return {
        "simulations": int(simulations),
        "drawdown_p50": float(np.percentile(drawdowns, 50)),
        "drawdown_p95": float(np.percentile(drawdowns, 95)),
        "drawdown_p99": float(np.percentile(drawdowns, 99)),
        "risk_of_ruin": float(ruined / max(1, int(simulations))),
        "cost_multiplier_p50": float(np.percentile(sampled_costs, 50)) if sampled_costs else 1.0,
        "cost_multiplier_p95": float(np.percentile(sampled_costs, 95)) if sampled_costs else 1.0,
    }


def stable_across_surface(results: Iterable[Mapping[str, float]],
                          tolerance: float = 0.20) -> bool:
    values = [
        float(row["expectancy_r"])
        for row in results
        if "expectancy_r" in row
    ]
    if not values:
        return False
    mean = float(np.mean(values))
    spread = max(values) - min(values)
    if abs(mean) < 0.5:
        return spread <= tolerance * 0.5
    if abs(mean) < 1e-12:
        return spread <= tolerance
    return spread / abs(mean) <= tolerance
