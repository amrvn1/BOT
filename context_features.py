"""Cross-asset context features derived only from completed owned data."""

from __future__ import annotations

from typing import Mapping, Optional
import numpy as np
import pandas as pd


def add_currency_strength(df: pd.DataFrame, fast: int = 20,
                          slow: int = 50) -> pd.Series:
    close = pd.to_numeric(df["close"], errors="coerce")
    fast_ma = close.ewm(span=fast, adjust=False).mean()
    slow_ma = close.ewm(span=slow, adjust=False).mean()
    return (fast_ma.shift(1) / slow_ma.shift(1) - 1.0).rename("currency_strength")


def usd_index_proxy(owned_data: Mapping[str, pd.DataFrame]) -> pd.Series:
    """Synthetic USD proxy from normalised returns of available own-data pairs."""
    weights = {
        "EURUSD": -1.0,
        "GBPUSD": -1.0,
        "AUDUSD": -1.0,
        "NZDUSD": -1.0,
        "USDJPY": 1.0,
        "USDCAD": 1.0,
        "USDCHF": 1.0,
    }
    aligned = {}
    for symbol, df in owned_data.items():
        if symbol not in weights or "time" not in df or "close" not in df:
            continue
        ret = pd.to_numeric(df["close"], errors="coerce").pct_change().shift(1)
        ret.index = pd.DatetimeIndex(pd.to_datetime(df["time"], utc=True))
        aligned[symbol] = weights[symbol] * ret
    if not aligned:
        return pd.Series(dtype="float64", name="usd_index_proxy")
    panel = pd.concat(aligned, axis=1).sort_index()
    return panel.mean(axis=1, skipna=True).rename("usd_index_proxy")


def add_pair_correlation(df: pd.DataFrame, symbol: str,
                         other_symbol: str,
                         owned_data: Mapping[str, pd.DataFrame],
                         window: int = 50) -> pd.DataFrame:
    out = df.copy()
    out["cross_asset_correlation"] = np.nan
    if symbol not in owned_data or other_symbol not in owned_data:
        return out
    left = owned_data[symbol]
    right = owned_data[other_symbol]
    if "time" not in left or "time" not in right:
        return out
    left_ret = pd.to_numeric(left["close"], errors="coerce").pct_change().shift(1)
    right_ret = pd.to_numeric(right["close"], errors="coerce").pct_change().shift(1)
    left_ret.index = pd.DatetimeIndex(pd.to_datetime(left["time"], utc=True))
    right_ret.index = pd.DatetimeIndex(pd.to_datetime(right["time"], utc=True))
    corr = left_ret.rolling(window).corr(right_ret).shift(1)
    corr = corr.reindex(pd.DatetimeIndex(pd.to_datetime(out["time"], utc=True)), method="pad")
    out["cross_asset_correlation"] = corr.to_numpy()
    return out


def add_context_features(df: pd.DataFrame,
                         owned_data: Optional[Mapping[str, pd.DataFrame]] = None,
                         symbol: str = "EURUSD") -> pd.DataFrame:
    out = df.copy()
    out["currency_strength"] = add_currency_strength(out)
    if owned_data:
        proxy = usd_index_proxy(owned_data)
        if len(proxy):
            proxy = proxy.reindex(pd.DatetimeIndex(pd.to_datetime(out["time"], utc=True)), method="pad")
            out["usd_index_proxy"] = proxy.to_numpy()
        out = add_pair_correlation(
            out,
            symbol,
            "USDCHF",
            owned_data,
        )
    return out
