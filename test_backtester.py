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


if __name__ == "__main__":
    unittest.main(verbosity=2)
