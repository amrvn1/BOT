"""Instrument metadata and risk sizing interface.

MT5-specific access is isolated behind SymbolInfoProvider so unit tests and
alternative execution adapters can supply the same normalized fields.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol


@dataclass(frozen=True)
class InstrumentInfo:
    name: str
    point: float
    digits: int
    tick_size: float
    tick_value: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level: int
    freeze_level: int

    @property
    def pip_size(self) -> float:
        # Broker quote convention: 3/5 digit quotes expose one pip as 10 points.
        return self.point * 10.0 if self.digits in (3, 5) else self.point


class SymbolInfoProvider(Protocol):
    def get(self, symbol: str) -> InstrumentInfo | None:
        ...


class MT5SymbolInfoProvider:
    """Adapter around mt5.symbol_info()."""

    def __init__(self, symbol_info_callable: Callable[[str], object]):
        self._symbol_info = symbol_info_callable

    def get(self, symbol: str) -> InstrumentInfo | None:
        raw = self._symbol_info(symbol)
        if raw is None:
            return None

        point = float(getattr(raw, "point", 0.0) or 0.0)
        digits = int(getattr(raw, "digits", 0) or 0)
        tick_size = float(getattr(raw, "trade_tick_size", 0.0) or 0.0)
        if tick_size <= 0:
            tick_size = point
        tick_value = float(getattr(raw, "trade_tick_value", 0.0) or 0.0)
        contract_size = float(getattr(raw, "trade_contract_size", 0.0) or 0.0)

        if point <= 0:
            return None

        return InstrumentInfo(
            name=str(getattr(raw, "name", symbol) or symbol),
            point=point,
            digits=digits,
            tick_size=tick_size,
            tick_value=tick_value,
            contract_size=contract_size,
            volume_min=float(getattr(raw, "volume_min", 0.01) or 0.01),
            volume_max=float(getattr(raw, "volume_max", 100.0) or 100.0),
            volume_step=float(getattr(raw, "volume_step", 0.01) or 0.01),
            stops_level=int(getattr(raw, "trade_stops_level", 0) or 0),
            freeze_level=int(getattr(raw, "trade_freeze_level", 0) or 0),
        )


def calculate_position_size(
    balance: float,
    risk_fraction: float,
    stop_distance: float,
    info: InstrumentInfo,
) -> float:
    """Risk-based lot size from broker tick size and tick value."""
    if (
        balance <= 0
        or risk_fraction <= 0
        or stop_distance <= 0
        or info.tick_size <= 0
        or info.tick_value <= 0
    ):
        return info.volume_min

    loss_per_lot = (stop_distance / info.tick_size) * info.tick_value
    if loss_per_lot <= 0:
        return info.volume_min

    lots = (balance * risk_fraction) / loss_per_lot
    step = info.volume_step if info.volume_step > 0 else 0.01
    lots = math.floor(lots / step) * step
    lots = max(info.volume_min, min(info.volume_max, lots))
    return round(lots, 8)
