"""DST-safe 17:00 New York trading-day utilities."""

from __future__ import annotations

from datetime import date
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


NY = ZoneInfo("America/New_York")


def ny_trading_day(timestamp: pd.Timestamp) -> date:
    ts = pd.Timestamp(timestamp)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    local = ts.tz_convert(NY)
    if local.hour >= 17:
        return local.date()
    return (local - pd.Timedelta(days=1)).date()


def derive_broker_offset_minutes(utc_times: Iterable[pd.Timestamp],
                                 broker_times: Iterable[pd.Timestamp]) -> int:
    utc_index = pd.DatetimeIndex(pd.to_datetime(list(utc_times), utc=True))
    broker_index = pd.DatetimeIndex(pd.to_datetime(list(broker_times)))
    if len(utc_index) != len(broker_index) or len(utc_index) == 0:
        raise ValueError("UTC and broker timestamps must have equal non-zero lengths")
    offsets = []
    for utc_ts, broker_ts in zip(utc_index, broker_index):
        utc_naive = utc_ts.tz_convert("UTC").tz_localize(None)
        broker_naive = broker_ts.tz_localize(None) if broker_ts.tz is not None else broker_ts
        offsets.append(int(round((broker_naive - utc_naive).total_seconds() / 60.0)))
    if not offsets:
        return 0
    median = int(np.median(offsets))
    if any(abs(offset - median) > 1440 for offset in offsets):
        raise ValueError("Broker offset is inconsistent by more than one day")
    return median


def derive_broker_offset_from_columns(df: pd.DataFrame,
                                      utc_column: str = "time",
                                      broker_column: str = "broker_time") -> int:
    if broker_column not in df or utc_column not in df:
        raise ValueError("Both UTC and broker-time columns are required")
    return derive_broker_offset_minutes(df[utc_column], df[broker_column])


def completed_trading_days(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "time" not in work:
        raise ValueError("DataFrame requires a time column")
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work["_trading_day"] = work["time"].apply(ny_trading_day)
    groups = work.groupby("_trading_day", sort=True)
    rows = []
    ordered_days = list(groups.groups)
    for index, trading_day in enumerate(ordered_days):
        group = groups.get_group(trading_day)
        partial = index == 0 or index == len(ordered_days) - 1
        rows.append({
            "trading_day": trading_day,
            "open": float(group["open"].iloc[0]) if "open" in group else np.nan,
            "high": float(group["high"].max()) if "high" in group else np.nan,
            "low": float(group["low"].min()) if "low" in group else np.nan,
            "close": float(group["close"].iloc[-1]) if "close" in group else np.nan,
            "partial": bool(partial),
            "rows": len(group),
        })
    completed = pd.DataFrame(rows)
    if completed.empty:
        return completed
    return completed.loc[~completed["partial"]].reset_index(drop=True)
