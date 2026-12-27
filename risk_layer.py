"""Offline and live risk-limit helpers."""

from __future__ import annotations

from typing import Iterable, Mapping


def loss_limit_reached(opening_equity: float, current_equity: float,
                       limit_fraction: float) -> bool:
    if opening_equity <= 0:
        return False
    loss_fraction = max(0.0, (opening_equity - current_equity) / opening_equity)
    return loss_fraction >= limit_fraction


def trade_count_limit_reached(trades_today: int, limit: int) -> bool:
    if limit <= 0:
        return False
    return trades_today >= limit


def consecutive_loss_limit_reached(results: Iterable[bool],
                                   limit: int) -> bool:
    if limit <= 0:
        return False
    streak = 0
    for loss in results:
        streak = streak + 1 if bool(loss) else 0
        if streak >= limit:
            return True
    return False


def currency_exposure_limit_reached(exposure: Mapping[str, float],
                                    limit_fraction: float) -> bool:
    if limit_fraction <= 0:
        return False
    return any(float(value) >= limit_fraction for value in exposure.values())


def total_risk_limit_reached(open_risk_fraction: float,
                             limit_fraction: float) -> bool:
    if limit_fraction <= 0:
        return False
    return float(open_risk_fraction) >= float(limit_fraction)


def kill_switch_reached(drawdown_fraction: float, error_rate: float,
                        drawdown_limit: float, error_limit: float) -> bool:
    return (
        float(drawdown_fraction) >= float(drawdown_limit)
        or float(error_rate) >= float(error_limit)
    )


def kelly_fraction(win_rate: float, payoff_ratio: float) -> float:
    """Offline Kelly fraction; caller must cap it before use."""
    p = min(1.0, max(0.0, float(win_rate)))
    b = max(0.0, float(payoff_ratio))
    if b <= 0:
        return 0.0
    return max(0.0, (p * b - (1.0 - p)) / b)


def leverage_limit_reached(notional: float, equity: float,
                           max_leverage: float) -> bool:
    if equity <= 0 or max_leverage <= 0:
        return True
    return float(notional) / float(equity) > float(max_leverage)


def stop_out_distance_ok(equity: float, used_margin: float,
                         stop_out_level: float) -> bool:
    if equity <= 0:
        return False
    equity_level = (float(equity) - float(used_margin)) / float(equity)
    return equity_level >= float(stop_out_level)
