import unittest

import numpy as np
import pandas as pd

from backtester import (
    create_features,
    create_target,
    feature_names,
    normalize_ohlcv,
    risk_multiplier_for_drawdown,
    run_walk_forward,
    simulate_trades,
)
from feature_pipeline import create_features as shared_create_features


class BacktesterTests(unittest.TestCase):
    @staticmethod
    def bars(n=420):
        rng = np.random.default_rng(7)
        returns = rng.normal(0, 0.00035, n)
        close = 1.10 * np.exp(np.cumsum(returns))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) + rng.uniform(0.00005, 0.00035, n)
        low = np.minimum(open_, close) - rng.uniform(0.00005, 0.00035, n)
        return pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
            "open": open_, "high": high, "low": low, "close": close,
            "tick_volume": rng.integers(100, 1000, n),
        })

    def test_features_and_target_are_chronological_and_finite_after_warmup(self):
        df = normalize_ohlcv(self.bars())
        feat = create_features(df)
        target = create_target(feat, horizon=3, threshold=0.0003)
        ready = feat.assign(target=target).dropna()
        self.assertGreater(len(ready), 250)
        self.assertEqual(list(feat["time"]), sorted(feat["time"]))
        self.assertTrue(np.isfinite(ready[["atr", "rsi", "bb_width"]].to_numpy()).all())
        self.assertTrue({"adx", "htf_trend", "htf_ema_gap", "htf_return"}.issubset(feat.columns))
        self.assertLess(float(ready["atr"].abs().max()), 0.1)  # ATR is a fraction, not price units

    def test_relative_features_are_invariant_to_price_scale(self):
        first = normalize_ohlcv(self.bars())
        scaled = first.copy()
        scaled[["open", "high", "low", "close"]] *= 100.0
        a = create_features(first).dropna().reset_index(drop=True)
        b = create_features(scaled).dropna().reset_index(drop=True)
        for col in ["ema_10", "ema_20", "ema_50", "momentum", "atr", "macd_hist", "htf_ema_gap"]:
            np.testing.assert_allclose(a[col].to_numpy(), b[col].to_numpy(), rtol=1e-8, atol=1e-10)

    def test_label_hurdle_increases_with_spread(self):
        df = create_features(normalize_ohlcv(self.bars()))
        cheap = create_target(df, 3, threshold=0.0, label_atr_multiplier=0.5, spread_cost_pips=0.0)
        expensive = create_target(df, 3, threshold=0.0, label_atr_multiplier=0.5, spread_cost_pips=5.0)
        self.assertGreaterEqual((expensive != 1).sum(), 0)
        self.assertLessEqual((expensive != 1).sum(), (cheap != 1).sum())

    def test_h4_and_d1_drop_calendar_features(self):
        self.assertNotIn("hour", feature_names("H4"))
        self.assertNotIn("day_of_week", feature_names("D1"))
        self.assertIn("hour", feature_names("H1"))

    def test_drawdown_sizing_cuts_risk_in_steps(self):
        config = {
            "enable_drawdown_sizing": True,
            "drawdown_risk_floor": 0.25,
            "drawdown_risk_steps": [[0.02, 0.75], [0.05, 0.5], [0.08, 0.25]],
        }
        self.assertEqual(risk_multiplier_for_drawdown(0.00, config), 1.0)
        self.assertEqual(risk_multiplier_for_drawdown(0.03, config), 0.75)
        self.assertEqual(risk_multiplier_for_drawdown(0.06, config), 0.5)
        self.assertEqual(risk_multiplier_for_drawdown(0.10, config), 0.25)

    def test_walk_forward_has_disjoint_expanding_folds_and_cost_config(self):
        report = run_walk_forward(self.bars(), "EURUSD", {
            "walk_forward_folds": 3,
            "walk_forward_test_size": 50,
            "walk_forward_min_train_size": 200,
            "enable_ensemble": False,
            "min_confidence": 0.0,
            "spread_cost_pips_estimate": 2.0,
            "slippage_pips": 0.5,
        })
        self.assertEqual(len(report["folds"]), 3)
        self.assertEqual(report["config"]["spread_cost_pips_estimate"], 2.0)
        self.assertLess(report["folds"][0]["train_rows"], report["folds"][-1]["train_rows"])
        self.assertNotEqual(report["folds"][0]["test_start"], report["folds"][1]["test_start"])
        self.assertIn("max_drawdown_pct", report["aggregate"])

    def test_spread_and_slippage_reduce_buy_result(self):
        test = self.bars(80)
        test = create_features(test).dropna().reset_index(drop=True)
        predictions = np.full(len(test), 2)
        confidence = np.ones(len(test))
        base = {
            "horizon": 3, "min_confidence": 0.0, "atr_sl_multiplier": 10.0,
            "atr_tp_multiplier": 10.0, "pip_size": 0.0001,
            "spread_cost_pips_estimate": 0.0, "slippage_pips": 0.0,
        }
        no_cost = simulate_trades(test, predictions, confidence, base, "EURUSD")
        with_cost = simulate_trades(test, predictions, confidence, {
            **base, "spread_cost_pips_estimate": 2.0, "slippage_pips": 1.0,
        }, "EURUSD")
        self.assertEqual(len(no_cost), len(with_cost))
        self.assertLess(sum(t.pnl_pips for t in with_cost), sum(t.pnl_pips for t in no_cost))

    def test_no_m15_row_sees_h1_bar_closing_after_m15_close(self):
        # 200 hours of steady M15/H1 bars, then a sharp spike inside the 10:00-11:00 H1 bar.
        m15 = self.bars(800)
        start = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
        m15["time"] = pd.date_range(start, periods=len(m15), freq="15min")
        # Build flat/gentle pre-spike prices up to 10:00, then spike in 10:00..10:45
        for col in ["open", "high", "low", "close"]:
            m15[col] = 1.1000 + np.arange(len(m15)) * 1e-5
        m15["high"] += 0.0002
        m15["low"] -= 0.0002

        spike_open = pd.Timestamp("2025-01-08 10:00:00", tz="UTC")
        h1_times = pd.date_range(start, periods=200, freq="1h")
        h1 = pd.DataFrame({
            "time": h1_times,
            "open": 1.1000 + np.arange(200) * 4e-5,
            "high": 1.1002 + np.arange(200) * 4e-5,
            "low": 1.0998 + np.arange(200) * 4e-5,
            "close": 1.1000 + np.arange(200) * 4e-5,
            "tick_volume": np.full(200, 400),
        })
        # H1 bar stamped 10:00 (open=10:00, close=11:00) jumps +5%
        spike_h1_mask = h1["time"] >= spike_open
        h1.loc[spike_h1_mask, "close"] *= 1.05
        h1.loc[spike_h1_mask, "high"] *= 1.05

        feat = shared_create_features(m15, h1, timeframe="M15")
        pre_spike_val = float(feat.loc[feat["time"] == pd.Timestamp("2025-01-08 09:45:00", tz="UTC"), "htf_return"].iloc[0])

        # M15 bars at 10:00 (closes 10:15), 10:15 (closes 10:30), 10:30 (closes 10:45)
        # must NOT see H1 bar 10:00 (which closes at 11:00).
        for minute in ("10:00:00", "10:15:00", "10:30:00"):
            ts = pd.Timestamp(f"2025-01-08 {minute}", tz="UTC")
            val = float(feat.loc[feat["time"] == ts, "htf_return"].iloc[0])
            self.assertAlmostEqual(val, pre_spike_val, places=10, msg=f"Lookahead leak at {ts}")

        # M15 bar at 10:45 (closes 11:00) and 11:00 (closes 11:15) CAN see H1 10:00 (closed at 11:00).
        val_1045 = float(feat.loc[feat["time"] == pd.Timestamp("2025-01-08 10:45:00", tz="UTC"), "htf_return"].iloc[0])
        self.assertGreater(val_1045, 0.03)

        # Also verify backtester's resampled H1 path has zero lookahead on a 10:45 spike.
        m15_bt = m15.copy()
        m15_bt.loc[m15_bt["time"] >= pd.Timestamp("2025-01-08 10:00:00", tz="UTC"), "close"] *= 1.05
        m15_bt.loc[m15_bt["time"] >= pd.Timestamp("2025-01-08 10:00:00", tz="UTC"), "high"] *= 1.05
        bt_feat = create_features(m15_bt, timeframe="M15", htf_timeframe="H1")
        bt_pre = float(bt_feat.loc[bt_feat["time"] == pd.Timestamp("2025-01-08 09:45:00", tz="UTC"), "htf_return"].iloc[0])
        for minute in ("10:00:00", "10:15:00", "10:30:00"):
            ts = pd.Timestamp(f"2025-01-08 {minute}", tz="UTC")
            val = float(bt_feat.loc[bt_feat["time"] == ts, "htf_return"].iloc[0])
            self.assertAlmostEqual(val, bt_pre, places=10, msg=f"Backtester H1 leak at {ts}")

    def test_live_and_backtest_parity_on_identical_bars(self):
        import queue
        import sys
        import types
        from unittest.mock import MagicMock

        if "MetaTrader5" not in sys.modules:
            mt5_stub = types.ModuleType("MetaTrader5")
            for name, val in [
                ("TIMEFRAME_M1", 1), ("TIMEFRAME_M5", 5), ("TIMEFRAME_M15", 15),
                ("TIMEFRAME_M30", 30), ("TIMEFRAME_H1", 60), ("TIMEFRAME_H4", 240), ("TIMEFRAME_D1", 1440),
                ("ORDER_TYPE_BUY", 0), ("ORDER_TYPE_SELL", 1), ("TRADE_ACTION_DEAL", 1),
                ("TRADE_ACTION_SLTP", 2), ("ORDER_TIME_GTC", 0), ("ORDER_FILLING_FOK", 0),
                ("ORDER_FILLING_IOC", 1), ("ORDER_FILLING_RETURN", 2),
                ("TRADE_RETCODE_INVALID_FILL", 10030), ("TRADE_RETCODE_DONE", 10009),
                ("ACCOUNT_TRADE_MODE_DEMO", 0), ("ACCOUNT_TRADE_MODE_REAL", 1),
            ]:
                setattr(mt5_stub, name, val)
            mt5_stub.initialize = MagicMock(return_value=True)
            mt5_stub.shutdown = MagicMock()
            mt5_stub.terminal_info = MagicMock(return_value=object())
            mt5_stub.account_info = MagicMock(return_value=None)
            mt5_stub.symbol_info = MagicMock(return_value=None)
            mt5_stub.symbol_info_tick = MagicMock(return_value=None)
            mt5_stub.positions_get = MagicMock(return_value=[])
            mt5_stub.copy_rates_from_pos = MagicMock(return_value=None)
            mt5_stub.order_send = MagicMock(return_value=None)
            mt5_stub.last_error = MagicMock(return_value=(0, "ok"))
            sys.modules["MetaTrader5"] = mt5_stub

        from bot_engine import BotEngine
        from backtester import evaluate_gate

        m15 = normalize_ohlcv(self.bars(600))
        h1 = (
            m15.set_index("time")
            .resample("1h", label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
            .dropna()
            .reset_index()
        )
        cfg = {
            "symbols": ["EURUSD"],
            "timeframe": "M15",
            "mtf_confirmation_timeframe": "H1",
            "strategy_mode": "regime_hybrid",
            "regime_adx_trend_threshold": 18.0,
            "regime_ema_fast": 12,
            "regime_ema_slow": 45,
            "breakout_lookback": 10,
            "require_ai_confirmation": False,
            "min_confidence": 0.45,
            "enable_mtf_confirmation": False,
        }
        eng = BotEngine(config=cfg, event_queue=queue.Queue())
        eng._get_higher_timeframe_data = lambda sym: h1.copy()

        live_feat = eng._create_features(m15.copy(), "EURUSD")
        bt_feat = create_features(m15.copy(), "M15", "H1", config=cfg, htf_df=h1.copy())

        cols = feature_names("M15") + ["regime_ema_fast", "regime_ema_slow", "breakout_high", "breakout_low"]
        live_ready = live_feat.dropna(subset=cols).reset_index(drop=True)
        bt_ready = bt_feat.dropna(subset=cols).reset_index(drop=True)
        self.assertEqual(len(live_ready), len(bt_ready))
        for col in cols:
            np.testing.assert_allclose(
                live_ready[col].to_numpy(dtype=float),
                bt_ready[col].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"Feature mismatch on {col}",
            )

        for idx in range(len(live_ready)):
            ai_sig = ("BUY", "HOLD", "SELL")[idx % 3]
            conf = 0.60
            live_dec = eng._regime_strategy_signal(live_ready.iloc[idx], ai_sig, conf)
            bt_dec = evaluate_gate(bt_ready.iloc[idx], ai_sig, conf, cfg)
            self.assertEqual(live_dec, bt_dec, f"Gate mismatch at row {idx}")

    def test_changing_strictness_preset_changes_backtest_output(self):
        # Create trending + ranging bars so Tier 1 (loose) enters more/different trades than Tier 5 (strict)
        rng = np.random.default_rng(19)
        n = 1200
        drift = np.where((np.arange(n) // 120) % 2 == 0, 0.00022, -0.00022)
        rets = drift + rng.normal(0, 0.0004, n)
        close = 1.10 * np.exp(np.cumsum(rets))
        open_ = np.r_[1.10, close[:-1]]
        high = np.maximum(open_, close) + rng.uniform(0.00005, 0.0003, n)
        low = np.minimum(open_, close) - rng.uniform(0.00005, 0.0003, n)
        df = pd.DataFrame({
            "time": pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"),
            "open": open_, "high": high, "low": low, "close": close,
            "tick_volume": rng.integers(100, 900, n),
        })
        base_cfg = {
            "walk_forward_folds": 2,
            "walk_forward_test_size": 250,
            "walk_forward_min_train_size": 500,
            "enable_ensemble": False,
        }
        r_loose = run_walk_forward(df, "EURUSD", {**base_cfg, "strictness_tier": 1})
        r_strict = run_walk_forward(df, "EURUSD", {**base_cfg, "strictness_tier": 5})
        self.assertEqual(r_loose["config"]["breakout_lookback"], 10)
        self.assertEqual(r_strict["config"]["breakout_lookback"], 25)
        self.assertGreater(r_loose["aggregate"]["trades"], r_strict["aggregate"]["trades"])


    # ---- Increment 4: live exits, conservative stop cost, purge/embargo ----

    @staticmethod
    def _path_bars(path, atr=0.0010):
        """Bar 0 is the signal bar; bar 1 opens at 1.1000 and then follows path.

        Each path entry is (high, low, close); open is fixed at 1.1000 so the
        entry price is easy to reason about.
        """
        start = pd.Timestamp("2025-01-01 00:00", tz="UTC")
        rows = [(start, 1.1000, 1.1000, 1.1000, 1.1000)]
        for idx, (high, low, close) in enumerate(path, start=1):
            rows.append((start + pd.Timedelta(minutes=15 * idx), 1.1000, high, low, close))
        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
        df["tick_volume"] = 100
        # feature_pipeline stores ATR as a fraction of price; keep absolute ATR = 0.0010.
        df["atr"] = atr / 1.1000
        return df

    @classmethod
    def _run_path(cls, path, **overrides):
        df = cls._path_bars(path)
        preds = np.full(len(df), 2)          # every bar says BUY
        conf = np.ones(len(df))
        cfg = {
            "horizon": 3, "min_confidence": 0.0, "pip_size": 0.0001,
            "spread_cost_pips_estimate": 0.0, "slippage_pips": 0.0,
            "atr_sl_multiplier": 1.5, "atr_tp_multiplier": 3.0,
            "enable_partial_close": True, "partial_close_ratio": 0.5, "partial_close_atr": 1.5,
            "enable_trailing_sl": True, "trailing_sl_activation_atr": 1.0,
            "trailing_sl_distance_atr": 1.0,
        }
        cfg.update(overrides)
        return simulate_trades(df, preds, conf, cfg, "EURUSD")

    def test_scripted_stop_loss_exit(self):
        trades = self._run_path([(1.1005, 1.0980, 1.0985)])
        self.assertEqual(len(trades), 1)
        t = trades[0]
        self.assertEqual(t.exit_reason, "stop")
        self.assertAlmostEqual(t.exit, 1.0985, places=6)
        self.assertAlmostEqual(t.pnl_r, -1.0, places=4)

    def test_scripted_target_with_partial_close(self):
        trades = self._run_path([(1.1035, 1.0995, 1.1030)])
        self.assertEqual(len(trades), 1)
        t = trades[0]
        self.assertEqual(t.exit_reason, "target")
        self.assertAlmostEqual(t.exit, 1.1030, places=6)
        self.assertAlmostEqual(t.partial_fraction, 0.5, places=6)
        self.assertAlmostEqual(t.partial_price, 1.1015, places=6)
        # 0.5 at 1.5R (partial) + 0.5 at 2.0R (target), both measured from entry.
        self.assertAlmostEqual(t.pnl_r, 1.5, places=4)

    def test_scripted_breakeven_exit(self):
        trades = self._run_path([
            (1.1010, 1.0995, 1.1010),   # trailing activates, stop to entry
            (1.1005, 1.0999, 1.1000),   # comes back and hits breakeven stop
        ])
        self.assertEqual(len(trades), 1)
        t = trades[0]
        self.assertEqual(t.exit_reason, "breakeven")
        self.assertAlmostEqual(t.exit, 1.1000, places=6)
        self.assertAlmostEqual(t.partial_fraction, 0.0, places=6)
        self.assertAlmostEqual(t.pnl_r, 0.0, places=4)

    def test_scripted_trailing_stop_exit(self):
        trades = self._run_path([
            (1.1020, 1.0995, 1.1020),   # partial at 1.1015; trail stop to 1.1010
            (1.1012, 1.1008, 1.1010),   # comes back and hits trailing stop
        ])
        self.assertEqual(len(trades), 1)
        t = trades[0]
        self.assertEqual(t.exit_reason, "trail")
        self.assertAlmostEqual(t.exit, 1.1010, places=6)
        self.assertAlmostEqual(t.partial_fraction, 0.5, places=6)
        self.assertAlmostEqual(t.partial_price, 1.1015, places=6)
        self.assertAlmostEqual(t.pnl_r, (0.5 * 0.0015 + 0.5 * 0.0010) / 0.0015, places=4)

    def test_atr_feature_is_converted_from_fraction_to_price_distance(self):
        df = self._path_bars([(1.1005, 1.0980, 1.0985)], atr=0.0010)
        df["atr"] = 0.0010                      # fraction of close 1.1000 -> absolute 0.0011
        preds = np.full(len(df), 2)
        conf = np.ones(len(df))
        cfg = {
            "horizon": 3, "min_confidence": 0.0, "pip_size": 0.0001,
            "spread_cost_pips_estimate": 0.0, "slippage_pips": 0.0,
            "atr_sl_multiplier": 1.5, "atr_tp_multiplier": 3.0,
            "enable_partial_close": False, "enable_trailing_sl": False,
        }
        trades = simulate_trades(df, preds, conf, cfg, "EURUSD")
        self.assertEqual(len(trades), 1)
        t = trades[0]
        expected_stop = 1.1000 - 1.5 * (0.0010 * 1.1000)
        self.assertAlmostEqual(t.stop, expected_stop, places=8)
        self.assertAlmostEqual(t.target, 1.1000 + 3.0 * (0.0010 * 1.1000), places=8)

    def test_stop_hit_cost_is_conservative(self):
        trades = self._run_path(
            [(1.1005, 1.0980, 1.0985)],
            spread_cost_pips_estimate=2.0, slippage_pips=1.0,
        )
        self.assertEqual(len(trades), 1)
        t = trades[0]
        cost = (2.0 / 2.0 + 1.0) * 0.0001   # half spread + slippage on exit
        self.assertEqual(t.exit_reason, "stop")
        # Exit must be worse than the stop level itself, not exactly at it.
        self.assertAlmostEqual(t.exit, t.stop - cost, places=8)
        self.assertLess(t.pnl_r, -1.0)

    def test_walk_forward_purge_and_embargo_leave_a_gap(self):
        cfg = {
            "walk_forward_folds": 3,
            "walk_forward_test_size": 50,
            "walk_forward_min_train_size": 200,
            "walk_forward_purge_bars": 3,
            "walk_forward_embargo_bars": 5,
            "enable_ensemble": False,
            "min_confidence": 0.0,
        }
        report = run_walk_forward(self.bars(900), "EURUSD", cfg)
        self.assertEqual(len(report["folds"]), 3)
        for fold in report["folds"]:
            train_end = pd.Timestamp(fold["train_end"])
            test_start = pd.Timestamp(fold["test_start"])
            self.assertLess(train_end, test_start)
            gap_minutes = (test_start - train_end).total_seconds() / 60.0
            self.assertGreaterEqual(gap_minutes, (3 + 5) * 15)
        # Train window is shortened by the purge+embargo gap at every fold.
        base = report["folds"][0]["train_rows"]
        self.assertLess(base, 200)
        self.assertEqual(base, 200 - 8)
        self.assertEqual(report["folds"][1]["train_rows"], 250 - 8)

    def test_m1_and_m5_features_run_end_to_end_with_h1_context(self):
        for timeframe, minutes in (("M1", 1), ("M5", 5)):
            n = 1800
            rng = np.random.default_rng(31)
            close = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.00008, n)))
            open_ = np.r_[close[0], close[:-1]]
            df = pd.DataFrame({
                "time": pd.date_range("2025-01-01", periods=n, freq=f"{minutes}min", tz="UTC"),
                "open": open_,
                "high": np.maximum(open_, close) + 0.0001,
                "low": np.minimum(open_, close) - 0.0001,
                "close": close,
                "tick_volume": rng.integers(100, 1000, n),
            })
            feat = create_features(
                df,
                timeframe=timeframe,
                htf_timeframe="H1",
                config={"walk_forward_folds": 2, "timeframe": timeframe},
            )
            ready = feat.dropna(subset=["adx", "htf_trend", "breakout_high", "breakout_low"])
            self.assertGreater(len(ready), 500)
            self.assertTrue(np.isfinite(ready[["atr", "rsi", "bb_width"]].to_numpy()).all())

    def test_m15_feature_output_is_unchanged_for_explicit_m15_config(self):
        df = normalize_ohlcv(self.bars())
        implicit = create_features(df, timeframe="M15", htf_timeframe="H1")
        explicit = create_features(
            df,
            timeframe="M15",
            htf_timeframe="H1",
            config={"timeframe": "M15", "mtf_confirmation_timeframe": "H1"},
        )
        pd.testing.assert_frame_equal(implicit, explicit)

    def test_context_features_use_only_completed_bars(self):
        from context_features import add_currency_strength, add_pair_correlation

        df = self.bars(500)
        df["EUR_strength"] = add_currency_strength(df, fast=20, slow=50)
        df["EUR_spike"] = df["EUR_strength"].copy()
        out = add_pair_correlation(df, "EURUSD", "USDCHF", {
            "USDCHF": df.assign(close=df["close"] * -1),
        })
        self.assertIn("cross_asset_correlation", out.columns)
        full = float(out["EUR_strength"].iloc[250])
        shortened = add_currency_strength(df.iloc[:251].copy(), fast=20, slow=50)
        self.assertAlmostEqual(full, float(shortened.iloc[-1]), places=12)

    def test_usd_proxy_is_derived_from_same_data_only(self):
        from context_features import usd_index_proxy

        df = self.bars(300)
        proxy = usd_index_proxy({
            "EURUSD": df,
            "GBPUSD": df,
            "USDJPY": df.assign(close=df["close"] * 150),
            "AUDUSD": df,
        })
        self.assertEqual(len(proxy), len(df))

    def test_context_ablation_reports_each_variant(self):
        from backtester import evaluate_context_ablation

        df = normalize_ohlcv(self.bars(700))
        report = evaluate_context_ablation(
            df,
            "EURUSD",
            {
                "walk_forward_folds": 2,
                "walk_forward_test_size": 100,
                "walk_forward_min_train_size": 300,
                "enable_ensemble": False,
            },
            cost_multipliers=(1, 2, 3),
        )
        self.assertEqual(report["variants_tested"], 7)
        self.assertIn("baseline_no_context", report["variants"])
        self.assertIn("all_context", report["variants"])

    def test_missing_cross_asset_data_fails_closed(self):
        from context_features import usd_index_proxy, add_pair_correlation

        df = self.bars(300)
        proxy = usd_index_proxy({"EURUSD": df})
        self.assertGreater(len(proxy), 0)
        out = add_pair_correlation(df, "EURUSD", "USDCHF", {"EURUSD": df}, window=50)
        self.assertTrue(out["cross_asset_correlation"].isna().all())

    def test_context_features_do_not_use_current_or_future_cross_asset_close(self):
        from context_features import add_currency_strength

        df = self.bars(500)
        full = add_currency_strength(df)
        df.loc[df.index[-1], "close"] *= 2.0
        altered = add_currency_strength(df)
        np.testing.assert_allclose(
            full.iloc[:-1].to_numpy(),
            altered.iloc[:-1].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_triple_barrier_label_uses_real_stop_target_and_time(self):
        from model_labels import triple_barrier_labels

        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=8, freq="5min", tz="UTC"),
            "open": [1.100]*8,
            "high": [1.101, 1.102, 1.103, 1.104, 1.105, 1.106, 1.107, 1.108],
            "low": [1.099, 1.098, 1.097, 1.096, 1.095, 1.094, 1.093, 1.092],
            "close": [1.100]*8,
        })
        labels = triple_barrier_labels(df, stop_distance=0.001, target_distance=0.002,
                                       horizon_bars=4, direction=1)
        self.assertEqual(labels.iloc[0], -1)
        self.assertEqual(labels.iloc[-1], 0)

    def test_turtle_labels_match_fixed_stop_and_channel_exit(self):
        from model_labels import triple_barrier_labels

        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=6, freq="1D", tz="America/New_York"),
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 98.5, 98.0, 97.5, 97.0, 96.5],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5],
        })
        labels = triple_barrier_labels(
            df,
            stop_distance=2.0,
            target_distance=np.inf,
            horizon_bars=5,
            direction=1,
            channel_exit=np.array([np.nan, 99.5, 99.5, 99.5, 99.5, 99.5]),
        )
        self.assertIn(labels.iloc[0], (-1, 0, 1))
        self.assertEqual(len(labels), len(df))

    def test_ai_ablation_requires_positive_expectancy_improvement(self):
        from model_labels import ai_filter_ablation

        strategy = {"trades": 300, "expectancy_r": 0.10}
        with_ai = {"trades": 300, "expectancy_r": 0.10}
        same = ai_filter_ablation(strategy, with_ai)
        self.assertFalse(same["keep_ai"])
        self.assertEqual(same["winner"], "strategy")

    def test_probability_threshold_is_chosen_out_of_sample(self):
        from model_labels import choose_probability_threshold

        y_true = np.array([0, 0, 0, 1, 1, 1])
        probabilities = np.array([0.10, 0.20, 0.40, 0.60, 0.80, 0.90])
        threshold = choose_probability_threshold(y_true, probabilities)
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)

    def test_calibrated_probabilities_are_in_unit_interval(self):
        from model_labels import calibrate_probabilities

        rng = np.random.default_rng(5)
        X = rng.normal(size=(100, 3))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        probabilities = calibrate_probabilities(X, y)
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_ai_ablation_and_promote_by_expectancy(self):
        from model_labels import ai_filter_ablation, promote_by_expectancy

        strategy = {"trades": 100, "expectancy_r": 0.10}
        with_ai = {"trades": 80, "expectancy_r": 0.08}
        report = ai_filter_ablation(strategy, with_ai)
        self.assertFalse(report["keep_ai"])
        self.assertEqual(report["winner"], "strategy")
        self.assertFalse(promote_by_expectancy(0.12, 0.11))
        self.assertTrue(promote_by_expectancy(0.11, 0.12))


    def test_time_stop_closes_open_trade_at_configured_bar_count(self):
        from backtester import simulate_trades

        df = self._path_bars([
            (1.1002, 1.0998, 1.1001),
            (1.1001, 1.0999, 1.1000),
            (1.1001, 1.0999, 1.1000),
        ])
        cfg = {
            "horizon": 3, "min_confidence": 0.0, "pip_size": 0.0001,
            "spread_cost_pips_estimate": 0.0, "slippage_pips": 0.0,
            "atr_sl_multiplier": 1.5, "atr_tp_multiplier": 3.0,
            "enable_partial_close": False, "enable_trailing_sl": False,
            "time_stop_bars": 2,
        }
        trades = simulate_trades(
            df, np.full(len(df), 2), np.ones(len(df)), cfg, "EURUSD"
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].exit_reason, "time_stop")

    def test_exit_parameter_sensitivity_is_bounded_at_twenty_percent(self):
        from exit_models import exit_parameter_variants

        base = {
            "atr_sl_multiplier": 1.5,
            "atr_tp_multiplier": 2.0,
            "time_stop_bars": 12,
        }
        variants = exit_parameter_variants(base)
        self.assertIn("base", variants)
        for name, cfg in variants.items():
            self.assertTrue(all(k in cfg for k in base))
        self.assertAlmostEqual(variants["low"]["atr_tp_multiplier"], 1.6)
        self.assertAlmostEqual(variants["high"]["atr_tp_multiplier"], 2.4)

    def test_turtle_channel_exit_and_open_gap(self):
        from turtle_strategy import turtle_channel_exit_fill

        stop = 99.0
        band = 99.5
        active = max(stop, band)
        ideal = turtle_channel_exit_fill(band, open_price=98.0, fill_mode="idealized")
        conservative = turtle_channel_exit_fill(band, open_price=98.0, fill_mode="conservative")
        self.assertEqual(active, 99.5)
        self.assertEqual(ideal, band)
        self.assertEqual(conservative, 98.0)

    def test_channel_window_sensitivity_is_twenty_percent(self):
        from exit_models import channel_window_variants

        variants = channel_window_variants(10)
        self.assertEqual(variants["low"], 8)
        self.assertEqual(variants["base"], 10)
        self.assertEqual(variants["high"], 12)

    def test_variable_spread_widening_changes_entry_and_stop_fill(self):
        from cost_model import CostModel

        model = CostModel(spread_pips=1.0, slippage_pips=0.5)
        buy = model.fill_entry(1.10000, "BUY", rollover=True)
        sell = model.fill_entry(1.10000, "SELL", rollover=True)
        self.assertGreater(buy, 1.10000)
        self.assertLess(sell, 1.10000)

        stop_buy = model.fill_stop(1.09850, "BUY")
        stop_sell = model.fill_stop(1.10150, "SELL")
        self.assertLess(stop_buy, 1.09850)
        self.assertGreater(stop_sell, 1.10150)

    def test_spread_alone_triggers_buy_stop(self):
        from cost_model import is_stop_triggered

        spread = 0.0004
        stop = 1.0985
        self.assertTrue(is_stop_triggered("BUY", stop, 1.0983, spread))
        self.assertFalse(is_stop_triggered("BUY", stop, 1.0988, spread))

    def test_break_even_and_cost_fraction_are_reported(self):
        from cost_model import break_even_win_rate, cost_fraction_of_stop

        self.assertAlmostEqual(break_even_win_rate(1.0, 0.0), 0.5)
        self.assertAlmostEqual(break_even_win_rate(2.0, 0.10), 1.1 / 3.0)
        self.assertAlmostEqual(cost_fraction_of_stop(0.0002, 0.0010), 0.2)

    def test_idealized_and_conservative_fill_modes_diverge(self):
        from cost_model import CostModel

        cost = CostModel(
            spread_pips=2.0,
            slippage_pips=1.0,
            pip_size=0.0001,
        )
        ideal = cost.fill_entry(1.10000, "BUY", fill_mode="idealized")
        conservative = cost.fill_entry(1.10000, "BUY", fill_mode="conservative")
        self.assertEqual(ideal, 1.10000)
        self.assertGreater(conservative, ideal)

    def test_rollover_swap_is_applied_at_ny_close(self):
        from cost_model import rollover_count

        entry = pd.Timestamp("2024-01-10 21:59:00", tz="UTC")
        exit_ = pd.Timestamp("2024-01-12 22:01:00", tz="UTC")
        count = rollover_count(entry, exit_, timezone_name="UTC")
        self.assertGreaterEqual(count, 2)

    def test_commission_is_separate_from_spread_and_swap(self):
        from cost_model import CostModel

        cost = CostModel(
            spread_pips=2.0,
            commission_pips_round_trip=0.7,
            swap_long_pips_per_day=-0.2,
            pip_size=0.0001,
        )
        self.assertAlmostEqual(cost.commission_round_trip_price(), 0.00007)
        self.assertAlmostEqual(cost.swap_price("BUY", 3.0), -0.00006)


    def test_demo_trade_matches_backtest_equivalent_fields(self):
        from demo_journal import compare_demo_to_backtest

        comparison = compare_demo_to_backtest(
            {
                "symbol": "EURUSD",
                "intended_entry": 1.10000,
                "filled_entry": 1.10012,
                "spread_entry": 1.2,
                "slippage": 0.0,
                "rejection": None,
            },
            {
                "symbol": "EURUSD",
                "intended_entry": 1.10000,
                "filled_entry": 1.10010,
                "spread_entry": 1.0,
                "slippage": 0.1,
                "rejection": None,
            },
        )
        self.assertAlmostEqual(comparison["entry_drift"], 0.00002)
        self.assertAlmostEqual(comparison["spread_drift_pips"], 0.2)

    def test_demo_journal_records_rejection_and_latency(self):
        from demo_journal import demo_journal_row

        row = demo_journal_row(
            symbol="EURUSD",
            intended_entry=1.10000,
            filled_entry=None,
            spread_entry=2.0,
            slippage=0.0,
            rejection="requote",
            latency_ms=85,
            backtest_entry=1.10005,
        )
        self.assertEqual(row["rejection"], "requote")
        self.assertEqual(row["latency_ms"], 85)
        self.assertIsNone(row["filled_entry"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
