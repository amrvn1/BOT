import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import run_cost_stress
from evaluate import run_evaluation


def _trend_bars(n=1400, seed=21, base_price=1.10):
    rng = np.random.default_rng(seed)
    drift = np.where((np.arange(n) // 80) % 2 == 0, 0.00018, -0.00018)
    rets = drift + rng.normal(0, 0.0004, n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = np.r_[base_price, close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0.00005, 0.0003, n)
    low = np.minimum(open_, close) - rng.uniform(0.00005, 0.0003, n)
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "tick_volume": rng.integers(100, 900, n),
    })


class CostStressTests(unittest.TestCase):
    base_cfg = {
        "walk_forward_folds": 2,
        "walk_forward_test_size": 250,
        "walk_forward_min_train_size": 500,
        "enable_ensemble": False,
        "strictness_tier": 1,
        "min_confidence": 0.0,
        "spread_cost_pips_estimate": 1.5,
        "slippage_pips": 0.2,
    }

    def test_cost_stress_reports_each_level_and_symbol_metrics(self):
        report = run_cost_stress(_trend_bars(), "EURUSD", self.base_cfg, (1, 2, 3))
        self.assertEqual(list(report["levels"].keys()), ["1x", "2x", "3x"])
        self.assertEqual(report["symbol"], "EURUSD")
        for label, level in report["levels"].items():
            agg = level["aggregate"]
            for key in ("profit_factor", "expectancy_r", "max_drawdown_pct", "trades"):
                self.assertIn(key, agg, msg=f"{label} aggregate missing {key}")
            self.assertEqual(len(level["folds"]), len(report["levels"]["1x"]["folds"]))
            for fold in level["folds"]:
                for key in ("profit_factor", "expectancy_r", "max_drawdown_pct", "trades"):
                    self.assertIn(key, fold)

    def test_higher_cost_multiplier_does_not_improve_expectancy(self):
        report = run_cost_stress(_trend_bars(), "EURUSD", self.base_cfg, (1, 2, 3))
        agg = {k: v["aggregate"] for k, v in report["levels"].items()}
        self.assertGreater(agg["1x"]["trades"], 0)
        self.assertLessEqual(agg["2x"]["expectancy_r"], agg["1x"]["expectancy_r"] + 1e-9)
        self.assertLessEqual(agg["3x"]["expectancy_r"], agg["2x"]["expectancy_r"] + 1e-9)

    def test_cost_stress_scales_spread_and_slippage_together(self):
        report = run_cost_stress(_trend_bars(), "EURUSD", self.base_cfg, (1, 3))
        self.assertAlmostEqual(report["levels"]["3x"]["effective_costs"]["spread_cost_pips_estimate"], 4.5)
        self.assertAlmostEqual(report["levels"]["3x"]["effective_costs"]["slippage_pips"], 0.6)

    def test_directory_evaluation_reports_multiple_symbols_and_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _trend_bars(seed=3).to_csv(tmp_path / "EURUSD_M15.csv", index=False)
            _trend_bars(seed=4, base_price=1.27).to_csv(tmp_path / "GBPUSD_M15.csv", index=False)
            out = tmp_path / "report.json"
            cfg = {**self.base_cfg, "walk_forward_folds": 1, "walk_forward_test_size": 200,
                   "walk_forward_min_train_size": 400}
            report = run_evaluation(str(tmp_path), config=cfg, cost_multipliers=(1, 2, 3), output=str(out))
            self.assertEqual(sorted(report["per_symbol"].keys()), ["EURUSD", "GBPUSD"])
            self.assertTrue(out.is_file())
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(sorted(saved["per_symbol"].keys()), ["EURUSD", "GBPUSD"])
            for sym in ("EURUSD", "GBPUSD"):
                self.assertEqual(list(saved["per_symbol"][sym]["levels"].keys()), ["1x", "2x", "3x"])
            table = {(row["symbol"], row["cost"]): row for row in report["summary"]}
            self.assertEqual(set(table.keys()), {
                ("EURUSD", "1x"), ("EURUSD", "2x"), ("EURUSD", "3x"),
                ("GBPUSD", "1x"), ("GBPUSD", "2x"), ("GBPUSD", "3x"),
            })
            for row in table.values():
                for key in ("profit_factor", "expectancy_r", "max_drawdown_pct", "trades"):
                    self.assertIn(key, row)

    def test_explicit_h1_csv_is_used_instead_of_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            m15 = _trend_bars(seed=5)
            m15.to_csv(tmp_path / "EURUSD_M15.csv", index=False)
            h1 = (
                m15.set_index("time")
                .resample("1h", label="left", closed="left")
                .agg({"open": "first", "high": "max", "low": "min",
                      "close": "last", "tick_volume": "sum"})
                .dropna().reset_index()
            )
            h1.to_csv(tmp_path / "EURUSD_H1.csv", index=False)
            cfg = {**self.base_cfg, "walk_forward_folds": 1, "walk_forward_test_size": 200,
                   "walk_forward_min_train_size": 400}
            report = run_evaluation(str(tmp_path), config=cfg, cost_multipliers=(1,), output=None)
            sym = report["per_symbol"]["EURUSD"]
            self.assertEqual(sym["htf_source"], "csv")
            self.assertTrue(sym["htf_file"].endswith("EURUSD_H1.csv"))


class SessionAnalysisTests(unittest.TestCase):
    def test_session_and_overlap_classification(self):
        from session_analysis import classify_session

        self.assertEqual(classify_session(2), "SYDNEY")
        self.assertEqual(classify_session(9), "LONDON")
        self.assertEqual(classify_session(14), "LONDON_NEW_YORK_OVERLAP")
        self.assertEqual(classify_session(18), "NEW_YORK")

    def test_dst_window_conversion_to_broker_time(self):
        from session_analysis import broker_time

        utc = pd.Timestamp("2024-07-01 14:30:00", tz="UTC")
        london = broker_time(utc, "Europe/London")
        self.assertEqual(london.hour, 15)

    def test_regime_filter_requires_data_support(self):
        from session_analysis import regime_filter_allows

        strong_trend = pd.Series({
            "adx": 30.0,
            "atr": 0.001,
            "atr_percentile": 0.80,
            "bb_width": 0.002,
            "bb_width_percentile": 0.70,
            "range_compression": 0.20,
        })
        weak_chop = pd.Series({
            "adx": 12.0,
            "atr": 0.0002,
            "atr_percentile": 0.10,
            "bb_width": 0.0003,
            "bb_width_percentile": 0.10,
            "range_compression": 0.05,
        })
        cfg = {
            "enable_regime_filter": True,
            "adx_min": 25.0,
            "atr_percentile_min": 0.20,
            "bb_width_percentile_min": 0.20,
        }
        self.assertTrue(regime_filter_allows(strong_trend, cfg))
        self.assertFalse(regime_filter_allows(weak_chop, cfg))

    def test_spread_gate_rejects_wide_spread_for_small_expected_move(self):
        from session_analysis import spread_gate_allows

        cfg = {"spread_gate_fraction": 0.25}
        self.assertTrue(spread_gate_allows(0.00010, 0.0010, cfg))
        self.assertFalse(spread_gate_allows(0.00040, 0.0010, cfg))

    def test_news_blackout_has_explicit_fetch_failure_default(self):
        from session_analysis import news_blackout_allows

        cfg = {"news_calendar_fetched": False, "fail_closed_news_blackout": True}
        self.assertFalse(news_blackout_allows(cfg))
        cfg = {"news_calendar_fetched": True, "fail_closed_news_blackout": True}
        self.assertTrue(news_blackout_allows(cfg))

    def test_regime_filter_ablation_is_not_enabled_by_default(self):
        from backtester import run_cost_stress

        df = _trend_bars(n=1400)
        cfg = {
            **CostStressTests.base_cfg,
            "enable_regime_filter": False,
        }
        baseline = run_cost_stress(df, "EURUSD", cfg, (2,))
        filtered = run_cost_stress(
            df,
            "EURUSD",
            {**cfg, "enable_regime_filter": True, "adx_min": 25.0,
             "atr_percentile_min": 0.20, "bb_width_percentile_min": 0.20},
            (2,),
        )
        baseline_exp = baseline["levels"]["2x"]["aggregate"]["expectancy_r"]
        filtered_exp = filtered["levels"]["2x"]["aggregate"]["expectancy_r"]
        baseline_trades = baseline["levels"]["2x"]["aggregate"]["trades"]
        filtered_trades = filtered["levels"]["2x"]["aggregate"]["trades"]
        self.assertLessEqual(filtered_trades, baseline_trades)
        self.assertNotEqual(baseline_exp, filtered_exp)


class ModelLabelTests(unittest.TestCase):
    def test_ai_ablation_report_is_saved_for_all_cost_levels(self):
        from backtester import evaluate_ai_ablation

        df = _trend_bars(n=1400)
        report = evaluate_ai_ablation(
            df,
            "EURUSD",
            {
                "walk_forward_folds": 2,
                "walk_forward_test_size": 250,
                "walk_forward_min_train_size": 500,
                "enable_ensemble": False,
            },
            cost_multipliers=(1, 2, 3),
        )
        self.assertEqual(set(report["ablation"]), {"1x", "2x", "3x"})
        for result in report["ablation"].values():
            self.assertIn("winner", result)
            self.assertIn("keep_ai", result)


class TurtleModuleTests(unittest.TestCase):
    @staticmethod
    def daily_bars(n=40):
        time = pd.date_range("2024-01-01", periods=n, freq="1D", tz="America/New_York")
        close = pd.Series(100.0 + np.arange(n) * 0.1)
        high = close + 1.0
        low = close - 1.0
        open_ = close.shift(1).fillna(close)
        return pd.DataFrame({
            "time": time,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.full(n, 100),
        })

    def test_canonical_20_day_band_and_fixed_2x_atr_stop(self):
        from turtle_strategy import turtle_breakout

        df = self.daily_bars(50)
        result = turtle_breakout(df)
        self.assertIn("20_day_high", result)
        self.assertIn("20_day_low", result)
        self.assertIn("wilder_atr", result)
        self.assertIn("fixed_stop", result)
        self.assertLessEqual(len(result), len(df))
        self.assertTrue((result["fixed_stop"].dropna() <= result["entry"].dropna()).all())

    def test_10_day_exit_is_above_or_higher_stop(self):
        from turtle_strategy import turtle_breakout

        df = self.daily_bars(50)
        result = turtle_breakout(df)
        for i in range(21, len(result)):
            if result["position"].iloc[i] == 1:
                exit_band = result["10_day_low"].iloc[i]
                stop = result["fixed_stop"].iloc[i]
                self.assertGreaterEqual(result["active_exit"].iloc[i], max(exit_band, stop))

    def test_fill_modes_gap_is_reported(self):
        from turtle_strategy import turtle_entry_fill

        band = 101.0
        open_price = 101.20
        ideal = turtle_entry_fill(band, open_price, "idealized")
        conservative = turtle_entry_fill(band, open_price, "conservative")
        self.assertEqual(ideal, band)
        self.assertGreater(conservative, band)
        self.assertAlmostEqual(conservative - ideal, 0.20, places=12)

    def test_partial_entry_at_open_is_not_lookahead(self):
        from turtle_strategy import turtle_breakout

        df = self.daily_bars(40)
        full = turtle_breakout(df)
        shortened = turtle_breakout(df.iloc[:35].copy())
        common = min(len(full), len(shortened))
        pd.testing.assert_series_equal(
            full["long_signal"].iloc[:common],
            shortened["long_signal"].iloc[:common],
            check_names=False,
        )


class StrategyModuleTests(unittest.TestCase):
    @staticmethod
    def bars(n=600):
        rng = np.random.default_rng(44)
        close = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.0004, n)))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) + rng.uniform(0.0001, 0.0005, n)
        low = np.minimum(open_, close) - rng.uniform(0.0001, 0.0005, n)
        return pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
            "open": open_, "high": high, "low": low, "close": close,
            "tick_volume": rng.integers(100, 1000, n),
            "atr": rng.uniform(0.0005, 0.0015, n),
            "rsi": rng.uniform(20, 80, n),
        })

    def test_common_interface_and_canonical_rsi(self):
        from strategy_modules import available_modules, rsi_200ema_pullback

        self.assertIn("rsi_200ema_pullback", available_modules())
        out = rsi_200ema_pullback(self.bars())
        self.assertEqual(set(out.columns), {"direction", "stop_distance", "target_distance"})

    def test_confirmed_pivot_does_not_use_unconfirmed_last_leg(self):
        from strategy_modules import zigzag_confirmed_direction

        df = self.bars(300)
        df["close"] = 1.1000 + np.arange(300) * 0.0001
        df.loc[290:, "close"] = 1.1300
        out = zigzag_confirmed_direction(df, confirmation_bars=5)
        self.assertEqual(len(out), len(df))
        shortened = zigzag_confirmed_direction(df.iloc[:295].copy(), confirmation_bars=5)
        np.testing.assert_array_equal(
            out["direction"].iloc[:295].to_numpy(),
            shortened["direction"].to_numpy(),
        )

    def test_all_modules_finish_on_synthetic_dataframe(self):
        from strategy_modules import available_modules, run_module

        df = self.bars()
        for name in available_modules():
            out = run_module(name, df)
            self.assertEqual(len(out), len(df), name)
            self.assertEqual(set(out.columns), {"direction", "stop_distance", "target_distance"}, name)
            self.assertTrue(out["stop_distance"].dropna().ge(0).all(), name)

    def test_signals_only_use_information_through_each_bar(self):
        from strategy_modules import rsi_200ema_pullback

        df = self.bars(500)
        full = rsi_200ema_pullback(df)
        shortened = rsi_200ema_pullback(df.iloc[:250].copy())
        pd.testing.assert_series_equal(
            full["direction"].iloc[:250],
            shortened["direction"],
            check_names=False,
        )

    def test_module_walk_forward_evaluation_reports_all_levels(self):
        from backtester import evaluate_strategy_modules

        df = _trend_bars(n=1400)
        report = evaluate_strategy_modules(
            df,
            "EURUSD",
            {
                "walk_forward_folds": 2,
                "walk_forward_test_size": 250,
                "walk_forward_min_train_size": 500,
                "enable_ensemble": False,
            },
            cost_multipliers=(1, 2, 3),
            module_names=["rsi_200ema_pullback"],
        )
        self.assertEqual(report["variants_tested"], 1)
        levels = report["modules"]["rsi_200ema_pullback"]["levels"]
        self.assertEqual(set(levels), {"1x", "2x", "3x"})


class RobustnessTests(unittest.TestCase):
    def test_parameter_surface_is_reproducible(self):
        from robustness import parameter_surface

        surface = parameter_surface(
            base={"atr_sl": 1.5, "atr_tp": 2.0},
            steps={"atr_sl": (1.2, 1.5, 1.8), "atr_tp": (1.6, 2.0, 2.4)},
        )
        self.assertEqual(len(surface), 9)
        keys = [(r["atr_sl"], r["atr_tp"]) for r in surface]
        self.assertEqual(keys, sorted(set(keys)))

    def test_monte_carlo_resamples_trade_order(self):
        from robustness import monte_carlo_trade_resampling

        trade_returns = [1.0, -1.0, 0.5, -0.5, 2.0]
        report = monte_carlo_trade_resampling(
            trade_returns,
            simulations=500,
            ruin_fraction=0.20,
            seed=42,
        )
        self.assertEqual(report["simulations"], 500)
        self.assertIn("drawdown_p50", report)
        self.assertIn("drawdown_p95", report)
        self.assertIn("risk_of_ruin", report)

    def test_monte_carlo_is_deterministic(self):
        from robustness import monte_carlo_trade_resampling

        returns = [0.1, -0.2, 0.3, -0.1]
        a = monte_carlo_trade_resampling(returns, 100, 0.20, 7)
        b = monte_carlo_trade_resampling(returns, 100, 0.20, 7)
        self.assertEqual(a, b)

    def test_monte_carlo_resamples_cost_multipliers(self):
        from robustness import monte_carlo_trade_resampling

        report = monte_carlo_trade_resampling(
            [1.0, -1.0, 0.5, -0.5],
            simulations=300,
            ruin_fraction=0.20,
            seed=11,
            cost_multipliers=(1.0, 2.0, 3.0),
        )
        self.assertIn("cost_multiplier_p50", report)
        self.assertGreaterEqual(report["cost_multiplier_p95"], 1.0)
        self.assertLessEqual(report["cost_multiplier_p95"], 3.0)

    def test_narrow_parameter_peak_is_detectable(self):
        from robustness import stable_across_surface

        stable = [{"expectancy_r": 0.10}, {"expectancy_r": 0.09}, {"expectancy_r": 0.11}]
        peaked = [{"expectancy_r": 0.10}, {"expectancy_r": -0.50}, {"expectancy_r": 0.10}]
        self.assertTrue(stable_across_surface(stable, tolerance=0.20))
        self.assertFalse(stable_across_surface(peaked, tolerance=0.20))


class TradingDayTests(unittest.TestCase):
    def test_ny_boundary_moves_across_us_dst(self):
        from trading_day import ny_trading_day

        winter = pd.Timestamp("2024-01-10 22:00:00", tz="UTC")
        summer = pd.Timestamp("2024-07-10 21:00:00", tz="UTC")
        self.assertEqual(ny_trading_day(winter), pd.Timestamp("2024-01-10").date())
        self.assertEqual(ny_trading_day(summer), pd.Timestamp("2024-07-10").date())

    def test_broker_offset_comes_from_own_data(self):
        from trading_day import derive_broker_offset_minutes

        utc = pd.DatetimeIndex([
            "2024-03-08 12:00:00",
            "2024-03-08 13:00:00",
        ]).tz_localize("UTC")
        broker = pd.DatetimeIndex([
            "2024-03-08 14:00:00",
            "2024-03-08 15:00:00",
        ])
        self.assertEqual(derive_broker_offset_minutes(utc, broker), 120)

    def test_us_dst_and_broker_dst_can_disagree(self):
        from trading_day import ny_trading_day, derive_broker_offset_minutes

        us_before_switch = pd.Timestamp("2024-03-10 04:30:00", tz="UTC")
        us_after_switch = pd.Timestamp("2024-03-12 21:00:00", tz="UTC")
        broker_before = pd.DatetimeIndex([
            "2024-03-11 12:00:00",
        ]).tz_localize(None)
        utc_before = pd.DatetimeIndex([
            "2024-03-11 10:00:00",
        ]).tz_localize("UTC")
        self.assertEqual(ny_trading_day(us_before_switch), pd.Timestamp("2024-03-09").date())
        self.assertEqual(ny_trading_day(us_after_switch), pd.Timestamp("2024-03-12").date())
        self.assertEqual(derive_broker_offset_minutes(utc_before, broker_before), 120)

    def test_completed_days_discard_partial_first_day(self):
        from trading_day import completed_trading_days

        times = pd.to_datetime([
            "2024-03-08 21:00:00",
            "2024-03-09 22:00:00",
            "2024-03-10 22:00:00",
            "2024-03-11 21:59:00",
        ], utc=True)
        df = pd.DataFrame({
            "time": times,
            "high": [1.1, 1.2, 1.3, 1.4],
            "low": [1.0, 1.1, 1.2, 1.3],
            "close": [1.05, 1.15, 1.25, 1.35],
        })
        complete = completed_trading_days(df)
        self.assertEqual(len(complete), 2)
        self.assertFalse(complete.iloc[0]["partial"])

    def test_m30_features_run_end_to_end(self):
        from backtester import create_features

        rng = np.random.default_rng(9)
        n = 1800
        close = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.0001, n)))
        open_ = np.r_[close[0], close[:-1]]
        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n, freq="30min", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) + 0.0002,
            "low": np.minimum(open_, close) - 0.0002,
            "close": close,
            "tick_volume": rng.integers(100, 1000, n),
        })
        feat = create_features(df, timeframe="M30", htf_timeframe="H1")
        ready = feat.dropna(subset=["adx", "htf_trend", "breakout_high"])
        self.assertGreater(len(ready), 500)


class HoldoutTests(unittest.TestCase):
    def test_latest_twenty_percent_is_reserved(self):
        from holdout import split_holdout

        df = _trend_bars(n=1000)
        train, holdout = split_holdout(df, fraction=0.20)
        self.assertEqual(len(train), 800)
        self.assertEqual(len(holdout), 200)
        self.assertLess(train["time"].max(), holdout["time"].min())

    def test_holdout_runner_executes_only_once(self):
        from holdout import HoldoutRunner
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runner = HoldoutRunner(tmp)
            first = runner.run(lambda: {"profit_factor": 1.0})
            second = runner.run(lambda: {"profit_factor": 9.0})
            self.assertEqual(first["result"]["profit_factor"], 1.0)
            self.assertFalse(second["executed"])

    def test_holdout_gate_flags_synthetic_fail_without_real_data(self):
        from holdout import holdout_gate

        result = holdout_gate(
            profit_factor=0.7413,
            expectancy_r=-0.118,
            trades=130,
            positive_fold_ratio=0.20,
            real_broker_data=False,
        )
        self.assertFalse(result["pass"])
        self.assertIn("real broker data", " ".join(result["reasons"]).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
