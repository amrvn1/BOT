"""Broker-time session measurement and evidence-gated trade filters."""

from __future__ import annotations

from datetime import timezone
from typing import Iterable, Optional
import pandas as pd


def broker_time(timestamp: pd.Timestamp, timezone_name: str = "UTC") -> pd.Timestamp:
    ts = pd.Timestamp(timestamp)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    from zoneinfo import ZoneInfo
    return ts.tz_convert(ZoneInfo(timezone_name))


def classify_session(hour: int) -> str:
    h = int(hour) % 24
    if 7 <= h < 8:
        return "SYDNEY_LONDON_TRANSITION"
    if 0 <= h < 7:
        return "SYDNEY"
    if 8 <= h < 13:
        return "LONDON"
    if 13 <= h < 17:
        return "LONDON_NEW_YORK_OVERLAP"
    if 17 <= h < 21:
        return "NEW_YORK"
    if 21 <= h < 24:
        return "ROLLOVER"
    return "QUIET_ASIAN"


def describe_sessions(df: pd.DataFrame, spread_series: Optional[pd.Series] = None,
                     broker_timezone: str = "UTC") -> pd.DataFrame:
    work = df.copy()
    work["broker_time"] = work["time"].apply(lambda x: broker_time(x, broker_timezone))
    work["hour"] = work["broker_time"].apply(lambda x: x.hour)
    work["day_of_week"] = work["broker_time"].apply(lambda x: x.dayofweek)
    work["session"] = work["hour"].apply(classify_session)
    if spread_series is not None:
        work["spread"] = spread_series
    if "atr" not in work:
        work["atr"] = pd.NA

    rows = []
    for key, group in work.groupby(["session", "day_of_week"], dropna=False):
        session, dow = key
        rows.append({
            "session": session,
            "day_of_week": int(dow),
            "trade_count": int(len(group)),
            "spread_mean": float(group["spread"].mean()) if "spread" in group else None,
            "atr_mean": float(pd.to_numeric(group["atr"], errors="coerce").mean()),
        })
    return pd.DataFrame(rows)


def add_regime_columns(df: pd.DataFrame, bb_window: int = 20,
                       atr_window: int = 14) -> pd.DataFrame:
    out = df.copy()
    for col, window in (("atr", atr_window), ("bb_width", bb_window)):
        if col in out:
            ranks = pd.to_numeric(out[col], errors="coerce").rolling(window * 4).rank(pct=True)
            out[f"{col}_percentile"] = ranks
    if {"high", "low", "close"} <= set(out.columns):
        recent_range = out["high"].rolling(bb_window).max() - out["low"].rolling(bb_window).min()
        prior_range = out["high"].shift(bb_window).rolling(bb_window).max() - out["low"].shift(bb_window).rolling(bb_window).min()
        out["range_compression"] = (recent_range / prior_range.replace(0, pd.NA)).clip(upper=2.0)
    return out


def spread_gate_allows(spread_price: float, expected_move_price: float,
                       cfg: dict) -> bool:
    if spread_price <= 0:
        return True
    fraction = float(cfg.get("spread_gate_fraction", 0.25))
    if expected_move_price <= 0:
        return False
    return float(spread_price) / float(expected_move_price) <= fraction


def regime_filter_allows(row: pd.Series, cfg: dict) -> bool:
    if not cfg.get("enable_regime_filter", False):
        return True
    adx = float(row.get("adx", 0.0))
    if adx < float(cfg.get("adx_min", 25.0)):
        return False
    atr_pct = float(row.get("atr_percentile", 0.0))
    if atr_pct < float(cfg.get("atr_percentile_min", 0.20)):
        return False
    bb_pct = float(row.get("bb_width_percentile", 0.0))
    if bb_pct < float(cfg.get("bb_width_percentile_min", 0.20)):
        return False
    return True


def describe_trade_sessions(trades: Iterable[dict], broker_timezone: str = "UTC") -> pd.DataFrame:
    rows = []
    for trade in trades:
        ts = broker_time(pd.Timestamp(trade["entry_time"]), broker_timezone)
        rows.append({
            "session": classify_session(ts.hour),
            "day_of_week": ts.day_of_week,
            "pnl_r": float(trade["pnl_r"]),
        })
    if not rows:
        return pd.DataFrame(columns=["session", "day_of_week", "trades", "expectancy_r"])
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["session", "day_of_week"], as_index=False)
        .agg(trades=("pnl_r", "size"), expectancy_r=("pnl_r", "mean"))
        .sort_values(["session", "day_of_week"])
        .reset_index(drop=True)
    )


def filter_impact(trades: Iterable[dict], allowed: Iterable[dict]) -> dict:
    baseline = list(trades)
    kept = list(allowed)
    baseline_exp = sum(float(t["pnl_r"]) for t in baseline) / len(baseline) if baseline else 0.0
    kept_exp = sum(float(t["pnl_r"]) for t in kept) / len(kept) if kept else 0.0
    return {
        "baseline_trades": len(baseline),
        "filtered_trades": len(kept),
        "removed_trades": len(baseline) - len(kept),
        "baseline_expectancy_r": round(baseline_exp, 6),
        "filtered_expectancy_r": round(kept_exp, 6),
        "expectancy_change_r": round(kept_exp - baseline_exp, 6),
    }


def news_blackout_allows(cfg: dict) -> bool:
    fetched = bool(cfg.get("news_calendar_fetched", False))
    fail_closed = bool(cfg.get("fail_closed_news_blackout", True))
    if fail_closed and not fetched:
        return False
    return True
