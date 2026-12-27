"""Deliberately simple independent trade-list ledger.

This module intentionally does not import backtester.py or cost_model.py.
It recomputes running cash from trade P&L and separately reports component costs.
"""

from __future__ import annotations

from typing import Iterable, Mapping


def _per_trade_cash(trade: Mapping, initial_cash: float,
                    risk_per_trade: float,
                    risk_multiplier: float = 1.0) -> float:
    pnl_r = float(trade.get("pnl_r", 0.0) or 0.0)
    return float(initial_cash) * float(risk_per_trade) * float(risk_multiplier) * pnl_r


def reconcile_trade_list(trades: Iterable[Mapping],
                         initial_cash: float = 10000.0,
                         risk_per_trade: float = 0.01,
                         tolerance: float = 1e-6) -> dict:
    cash = float(initial_cash)
    peak = cash
    max_drawdown = 0.0
    reconciled_trades = []
    mismatch = []

    for index, trade in enumerate(trades):
        risk_multiplier = float(trade.get("risk_multiplier", 1.0) or 1.0)
        pnl_cash = _per_trade_cash(
            trade,
            cash,
            risk_per_trade,
            risk_multiplier,
        )
        cash += pnl_cash
        peak = max(peak, cash)
        drawdown = (peak - cash) / peak if peak > 0 else 0.0
        max_drawdown = max(max_drawdown, drawdown)

        spread = float(trade.get("spread_pips", 0.0) or 0.0)
        slippage = float(trade.get("slippage_pips", 0.0) or 0.0)
        commission = float(trade.get("commission_pips", 0.0) or 0.0)
        swap = float(trade.get("swap_pips", 0.0) or 0.0)
        component_cost = spread + slippage + commission + swap
        reported_cost = float(trade.get("cost_pips", component_cost) or component_cost)
        if abs(reported_cost - component_cost) > tolerance and component_cost == 0.0:
            spread = reported_cost
            component_cost = reported_cost
        elif abs(reported_cost - component_cost) > tolerance:
            mismatch.append({
                "trade": index,
                "reported_cost_pips": reported_cost,
                "component_cost_pips": component_cost,
                "reason": "component fields do not sum to reported round-trip cost",
            })

        reconciled_trade = dict(trade)
        reconciled_trade["pnl_cash"] = pnl_cash
        reconciled_trade["spread_pips"] = spread
        reconciled_trade["slippage_pips"] = slippage
        reconciled_trade["commission_pips"] = commission
        reconciled_trade["swap_pips"] = swap
        reconciled_trade["component_cost_pips"] = component_cost
        reconciled_trade["rollovers"] = int(trade.get("rollovers", 0) or 0)
        reconciled_trade["cash_after"] = cash
        reconciled_trade["drawdown_after"] = drawdown
        reconciled_trades.append(reconciled_trade)


    return {
        "initial_cash": float(initial_cash),
        "ending_cash": cash,
        "final_cash": cash,
        "max_drawdown_fraction": max_drawdown,
        "trades": reconciled_trades,
        "mismatch": mismatch,
        "reconciled": len(mismatch) == 0,
        "tolerance": tolerance,
    }
