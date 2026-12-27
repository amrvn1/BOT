"""Mockable live execution helpers for MT5 cache and failure handling."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Callable, Iterable, Optional


class IncrementalBarCache:
    def __init__(self, max_bars: int = 10000):
        self.max_bars = max(1, int(max_bars))
        self._cache: OrderedDict[tuple[str, str], OrderedDict[int, dict]] = OrderedDict()

    def update(self, symbol: str, timeframe: str, bars: Iterable[dict]) -> list[dict]:
        key = (str(symbol).upper(), str(timeframe).upper())
        table = self._cache.setdefault(key, OrderedDict())
        for bar in bars or []:
            try:
                stamp = int(bar["time"])
            except (KeyError, TypeError, ValueError):
                continue
            table[stamp] = dict(bar)
        while len(table) > self.max_bars:
            table.popitem(last=False)
        self._cache.move_to_end(key)
        return self.get(symbol, timeframe)

    def get(self, symbol: str, timeframe: str) -> list[dict]:
        table = self._cache.get((str(symbol).upper(), str(timeframe).upper()), OrderedDict())
        return [dict(bar) for bar in table.values()]


def tick_is_fresh(tick, now_epoch: float, max_age_sec: float = 5.0) -> bool:
    stamp = getattr(tick, "time", None)
    if stamp is None:
        stamp = getattr(tick, "time_msc", None)
        if stamp is not None:
            stamp = float(stamp) / 1000.0
    if stamp is None:
        return False
    age = float(now_epoch) - float(stamp)
    return 0.0 <= age <= float(max_age_sec)


class QuoteFreshness:
    """Decide whether quotes are updating, without comparing clocks.

    MT5 tick times are in broker server time, so they cannot be compared with
    the PC clock. A quote counts as fresh only if its timestamp is seen to
    change within ``max_age_sec`` as measured by the local monotonic clock.
    """

    def __init__(self, poll_sec: float = 0.2,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.poll_sec = float(poll_sec)
        self._clock = clock
        self._sleep = sleep
        # symbol -> (tick stamp, when last read, when a change was last seen)
        self._seen: dict = {}

    @staticmethod
    def _stamp(tick):
        return getattr(tick, "time_msc", None) or getattr(tick, "time", None)

    def is_fresh(self, symbol: str, read_tick: Callable, max_age_sec: float = 5.0) -> bool:
        """``read_tick(symbol)`` returns the latest tick. May wait up to ``max_age_sec``."""
        stamp = self._stamp(read_tick(symbol))
        if stamp is None:
            return False
        now = self._clock()
        previous = self._seen.get(symbol)
        if previous:
            old_stamp, read_at, changed_at = previous
            if stamp != old_stamp and now - read_at <= max_age_sec:
                self._seen[symbol] = (stamp, now, now)
                return True
            if stamp == old_stamp and changed_at is not None and now - changed_at <= max_age_sec:
                self._seen[symbol] = (stamp, now, changed_at)
                return True
        deadline = now + max_age_sec
        while self._clock() < deadline:
            self._sleep(self.poll_sec)
            latest = self._stamp(read_tick(symbol))
            if latest is not None and latest != stamp:
                seen_at = self._clock()
                self._seen[symbol] = (latest, seen_at, seen_at)
                return True
        self._seen[symbol] = (stamp, self._clock(), None)
        return False


def live_spread_allowed(info, max_spread_points: float) -> bool:
    spread = float(getattr(info, "spread", 0) or 0)
    return spread <= float(max_spread_points)


def classify_fill(retcode: int, requested_volume: float,
                  filled_volume: float) -> str:
    if int(retcode) != 10009:
        return "REJECTED"
    if float(filled_volume) + 1e-12 < float(requested_volume):
        return "PARTIAL"
    return "FULL"


def merge_fetched_bars(existing: list[dict],
                       fetched: Optional[list[dict]]) -> list[dict]:
    if fetched is None:
        return list(existing)
    return list(fetched)


def classify_order_type(order_name: str) -> str:
    name = str(order_name).upper()
    if "STOP_LOSS" in name:
        return "stop_loss"
    if "STOP" in name:
        return "stop"
    if "LIMIT" in name:
        return "limit"
    if "MARKET" in name:
        return "market"
    return "unknown"


def confirmed_bar_entry(signal_close: float, next_open: float,
                        bid: float, ask: float, side: str) -> float:
    """Conservative entry at the next executable side after confirmation."""
    del signal_close, next_open
    if str(side).upper() == "BUY":
        return float(ask)
    return float(bid)
