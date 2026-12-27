"""Conservative spread, slippage, commission, and fill model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class CostModel:
    spread_pips: float
    slippage_pips: float = 0.0
    rollover_spread_multiplier: float = 2.0
    rollover_slippage_multiplier: float = 2.0
    spread_widening_pips: float = 1.0
    entry_latency_bars: int = 0
    commission_pips_round_trip: float = 0.0
    swap_long_pips_per_day: float = 0.0
    swap_short_pips_per_day: float = 0.0
    pip_size: float = 0.0001

    @property
    def spread_price(self) -> float:
        return self.spread_pips * self.pip_size

    @property
    def slippage_price(self) -> float:
        return self.slippage_pips * self.pip_size

    def effective_spread_pips(self, rollover: bool = False, quiet_session: bool = False,
                              news: bool = False) -> float:
        spread = self.spread_pips
        if rollover:
            spread *= self.rollover_spread_multiplier
        if quiet_session and spread > 0:
            spread += self.spread_widening_pips
        if news:
            spread += 2.0 * self.spread_widening_pips
        return spread

    def fill_entry(self, mid_or_raw: float, direction: str,
                   rollover: bool = False, quiet_session: bool = False,
                   news: bool = False, fill_mode: str = "conservative") -> float:
        if fill_mode == "idealized":
            return float(mid_or_raw)
        spread = self.effective_spread_pips(rollover, quiet_session, news) * self.pip_size
        slippage = self.slippage_pips * (self.rollover_slippage_multiplier if rollover else 1.0) * self.pip_size
        if direction.upper() == "BUY":
            return mid_or_raw + spread / 2.0 + slippage
        return mid_or_raw - spread / 2.0 - slippage

    def fill_stop(self, stop: float, direction: str,
                  rollover: bool = False, gap_fill: Optional[float] = None) -> float:
        slip = self.slippage_pips * (self.rollover_slippage_multiplier if rollover else 1.0) * self.pip_size
        spread = self.spread_price / 2.0 if rollover is False else (
            self.effective_spread_pips(rollover=True) * self.pip_size / 2.0
        )
        fill = (
            stop - spread - slip if direction.upper() == "BUY"
            else stop + spread + slip
        )
        if gap_fill is not None:
            fill = gap_fill
        return fill

    def fill_target(self, target: float, direction: str,
                    rollover: bool = False) -> float:
        slip = self.slippage_pips * (self.rollover_slippage_multiplier if rollover else 1.0) * self.pip_size
        spread = self.effective_spread_pips(rollover=rollover) * self.pip_size / 2.0
        return target - spread - slip if direction.upper() == "BUY" else target + spread + slip

    def commission_round_trip_price(self) -> float:
        return self.commission_pips_round_trip * self.pip_size

    def swap_price(self, direction: str, days: float) -> float:
        pips = self.swap_long_pips_per_day if direction.upper() == "BUY" else self.swap_short_pips_per_day
        return pips * days * self.pip_size


def is_stop_triggered(direction: str, stop: float, quoted_low_or_high: float,
                      spread_price: float) -> bool:
    """Stop trigger using the quoted side and a spread-conservative test."""
    if direction.upper() == "BUY":
        return quoted_low_or_high <= stop + spread_price / 2.0
    return quoted_low_or_high >= stop - spread_price / 2.0


def break_even_win_rate(rr: float, cost_in_r: float) -> float:
    """Cost-adjusted break-even win rate for a trade with reward of rr R."""
    if rr <= -1.0:
        return 1.0
    return (1.0 + cost_in_r) / (1.0 + rr)


def cost_fraction_of_stop(cost_price: float, stop_distance: float) -> float:
    if stop_distance <= 0:
        return 0.0
    return cost_price / stop_distance


def rollover_count(entry_time, exit_time,
                   timezone_name: str = "America/New_York") -> int:
    entry = pd.Timestamp(entry_time)
    exit_ = pd.Timestamp(exit_time)
    if entry.tz is None:
        entry = entry.tz_localize("UTC")
    if exit_.tz is None:
        exit_ = exit_.tz_localize("UTC")
    if timezone_name != "UTC":
        entry = entry.tz_convert(timezone_name)
        exit_ = exit_.tz_convert(timezone_name)
    count = 0
    current = entry.normalize()
    while current <= exit_.normalize():
        if current.weekday() < 5:
            count += 1
        current += pd.Timedelta(days=1)
    return max(0, count - 1)
