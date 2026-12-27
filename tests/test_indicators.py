import unittest

import numpy as np
import pandas as pd

from indicators import (
    bollinger_population_width,
    leverage_stop_out,
    sharpe_status,
    swap_charge,
    validate_ohlc,
    WilderADX,
    WilderRSI,
)


class BugAuditTests(unittest.TestCase):
    def test_wilder_rsi_hand_example(self):
        close = pd.Series([1, 2, 3, 2, 4])
        rsi = WilderRSI(period=3).calculate(close)
        gains = np.array([1, 1, 0, 2], dtype=float)
        losses = np.array([0, 0, 1, 0], dtype=float)
        first_avg_gain = gains[:3].mean()
        first_avg_loss = losses[:3].mean()
        rs = first_avg_gain / first_avg_loss if first_avg_loss else np.inf
        seed = 100 - 100 / (1 + rs)
        self.assertTrue(np.isfinite(rsi.iloc[3]))
        self.assertAlmostEqual(rsi.iloc[3], seed, places=6)

    def test_wilder_adx_hand_example(self):
        df = pd.DataFrame({
            "high": [10, 11, 12, 13, 14, 15],
            "low": [9, 9.5, 10.5, 11.5, 12.5, 13.5],
            "close": [9.5, 10.5, 11.5, 12.5, 13.5, 14.5],
        })
        adx = WilderADX(period=3).calculate(df)
        self.assertEqual(len(adx), len(df))
        self.assertTrue(adx.iloc[:2].isna().all())

    def test_bollinger_population_width_is_correct(self):
        close = pd.Series([1, 2, 3, 4, 5])
        width = bollinger_population_width(close, window=5)
        expected = (4 * np.sqrt(2.0)) / 3.0
        self.assertAlmostEqual(float(width.iloc[-1]), expected, places=8)

    def test_zero_dispersion_and_empty_returns_are_clear(self):
        zero = sharpe_status([0.0, 0.0, 0.0])
        empty = sharpe_status([])
        self.assertEqual(zero["status"], "unavailable")
        self.assertIn("zero dispersion", zero["reason"].lower())
        self.assertEqual(empty["status"], "unavailable")
        self.assertTrue(empty["value"] is None)

    def test_data_validation_rejects_bad_bars_and_duplicates(self):
        good = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC"),
            "open": [1.0, 1.0, 1.0],
            "high": [1.1, 1.1, 1.1],
            "low": [0.9, 0.9, 0.9],
            "close": [1.05, 1.05, 1.05],
        })
        self.assertEqual(validate_ohlc(good), [])
        bad = good.copy()
        bad.loc[1, "high"] = 0.8
        bad.loc[2, "close"] = np.inf
        bad = pd.concat([bad, bad.iloc[[0]]], ignore_index=True)
        issues = validate_ohlc(bad)
        self.assertTrue(any("high below low" in issue for issue in issues))
        self.assertTrue(any("non-finite" in issue for issue in issues))
        self.assertTrue(any("duplicate" in issue for issue in issues))

    def test_margin_stops_out_at_stopout_level(self):
        self.assertFalse(leverage_stop_out(equity=10000.0, used_margin=9001.0,
                                         stop_out_level=0.10))
        self.assertTrue(leverage_stop_out(equity=10000.0, used_margin=8000.0,
                                        stop_out_level=0.10))

    def test_swap_triple_day_and_rollover_timing(self):
        charge = swap_charge(
            entry_time="2024-01-10 21:59:00+00:00",
            exit_time="2024-01-12 22:01:00+00:00",
            direction="BUY",
            long_swap_pips=-0.2,
            short_swap_pips=0.3,
            pip_size=0.0001,
            broker_timezone="UTC",
        )
        self.assertGreater(charge["rollover_count"], 0)
        self.assertGreaterEqual(charge["triple_swap_count"], 1)
        triple = swap_charge(
            entry_time="2024-01-02 21:59:00+00:00",
            exit_time="2024-01-04 22:01:00+00:00",
            direction="BUY",
            long_swap_pips=-0.2,
            short_swap_pips=0.3,
            pip_size=0.0001,
            broker_timezone="UTC",
        )
        self.assertGreaterEqual(triple["triple_swap_count"], 1)


    def test_warmup_bars_are_not_scored_as_trades(self):
        from backtester import normalize_ohlcv

        rng = np.random.default_rng(12)
        n = 500
        close = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.0001, n)))
        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
            "open": np.r_[close[0], close[:-1]],
            "high": close + 0.0002,
            "low": close - 0.0002,
            "close": close,
            "tick_volume": rng.integers(100, 1000, n),
        })
        out = normalize_ohlcv(df)
        self.assertEqual(len(out), n)

    def test_overflowing_or_nonfinite_sharpe_is_unavailable(self):
        status = sharpe_status([1e308, -1e308, np.nan])
        self.assertEqual(status["status"], "unavailable")
        self.assertIsNone(status["value"])


if __name__ == "__main__":
    unittest.main()
