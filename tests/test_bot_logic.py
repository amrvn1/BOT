"""
Dry-run test harness for mt5_ai_bot_v5.py

Stubs out the MetaTrader5 package so the bot's pure decision-logic
functions (position sizing, SL/TP, filters, risk cap, drift check)
can be unit-tested without a running MT5 terminal, without the
MetaTrader5 package installed, and without touching a real account.

Usage:
    The bot script lives in ../legacy/. From the project root, run:
        python test_bot_logic.py
"""

import sys
import types
import os
import tempfile
import unittest
import shutil
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

# ------------------------------------------------------------------
# Stub the MetaTrader5 module before the bot module is imported.
# ------------------------------------------------------------------

mt5_stub = types.ModuleType("MetaTrader5")

mt5_stub.TIMEFRAME_M1 = 1
mt5_stub.TIMEFRAME_M5 = 5
mt5_stub.TIMEFRAME_M15 = 15
mt5_stub.TIMEFRAME_M30 = 30
mt5_stub.TIMEFRAME_H1 = 60
mt5_stub.TIMEFRAME_H4 = 240
mt5_stub.TIMEFRAME_D1 = 1440

mt5_stub.ORDER_TYPE_BUY = 0
mt5_stub.ORDER_TYPE_SELL = 1
mt5_stub.TRADE_ACTION_DEAL = 1
mt5_stub.ORDER_TIME_GTC = 0
mt5_stub.TRADE_RETCODE_DONE = 10009
mt5_stub.TRADE_RETCODE_REQUOTE = 10004
mt5_stub.TRADE_RETCODE_PRICE_CHANGED = 10020
mt5_stub.TRADE_RETCODE_PRICE_OFF = 10021
mt5_stub.TRADE_RETCODE_TIMEOUT = 10012
mt5_stub.TRADE_RETCODE_CONNECTION = 10031
mt5_stub.SYMBOL_TRADE_MODE_DISABLED = 0
mt5_stub.SYMBOL_FILLING_FOK = 1
mt5_stub.SYMBOL_FILLING_IOC = 2
mt5_stub.ORDER_FILLING_FOK = 0
mt5_stub.ORDER_FILLING_IOC = 1
mt5_stub.ORDER_FILLING_RETURN = 2
mt5_stub.ACCOUNT_TRADE_MODE_DEMO = 0

mt5_stub.initialize = MagicMock(return_value=True)
mt5_stub.shutdown = MagicMock()
mt5_stub.account_info = MagicMock(return_value=None)
mt5_stub.symbol_info = MagicMock(return_value=None)
mt5_stub.symbol_info_tick = MagicMock(return_value=None)
mt5_stub.symbol_select = MagicMock(return_value=True)
mt5_stub.positions_get = MagicMock(return_value=None)
mt5_stub.copy_rates_from_pos = MagicMock(return_value=None)
mt5_stub.order_send = MagicMock(return_value=None)
mt5_stub.terminal_info = MagicMock(return_value=object())
mt5_stub.last_error = MagicMock(return_value=(0, "no error"))

sys.modules["MetaTrader5"] = mt5_stub

# Make sure the bot module (same folder as this file) is importable
# even though we're about to chdir into a scratch directory.
_script_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "legacy")
sys.path.insert(0, _script_dir)

# Run from a temp directory so config.json / bot_state.json / logs
# created on import don't clutter the real project folder.
_orig_dir = os.getcwd()
_tmp_dir = tempfile.mkdtemp(prefix="mt5_bot_test_")
os.chdir(_tmp_dir)

import mt5_ai_bot_v5 as bot  # noqa: E402


def tearDownModule():
    os.chdir(_orig_dir)
    shutil.rmtree(_tmp_dir, ignore_errors=True)


# ------------------------------------------------------------------
# Fakes
# ------------------------------------------------------------------

class FakeSymbolInfo:

    def __init__(self, digits=5, point=0.00001, trade_tick_size=0.00001,
                 trade_tick_value=1.0, volume_min=0.01, volume_max=100.0,
                 volume_step=0.01, spread=15, trade_mode=1,
                 filling_mode=1, name="EURUSD"):
        self.digits = digits
        self.point = point
        self.trade_tick_size = trade_tick_size
        self.trade_tick_value = trade_tick_value
        self.volume_min = volume_min
        self.volume_max = volume_max
        self.volume_step = volume_step
        self.spread = spread
        self.trade_mode = trade_mode
        self.filling_mode = filling_mode
        self.name = name


class FakePosition:

    def __init__(self, ticket=1, symbol="EURUSD", volume=0.1, price_open=1.1000,
                 sl=1.0980, tp=1.1040, magic=None, order_type=0, profit=0.0,
                 time=None):
        self.ticket = ticket
        self.symbol = symbol
        self.volume = volume
        self.price_open = price_open
        self.sl = sl
        self.tp = tp
        self.magic = magic if magic is not None else bot.CFG["magic_number"]
        self.type = order_type
        self.profit = profit
        self.time = time or datetime.now().timestamp()


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestPositionSizing(unittest.TestCase):

    def test_pip_size_5_digit(self):
        info = FakeSymbolInfo(digits=5, point=0.00001)
        self.assertAlmostEqual(bot.get_pip_size(info), 0.0001)

    def test_pip_size_3_digit(self):
        info = FakeSymbolInfo(digits=3, point=0.001)
        self.assertAlmostEqual(bot.get_pip_size(info), 0.01)

    def test_lot_size_scales_with_balance(self):
        info = FakeSymbolInfo()
        lots_small = bot.calculate_lot_size(1000, 0.0020, info)
        lots_large = bot.calculate_lot_size(10000, 0.0020, info)
        self.assertGreater(lots_large, lots_small)

    def test_lot_size_respects_min_max(self):
        info = FakeSymbolInfo(volume_min=0.01, volume_max=0.5)
        lots = bot.calculate_lot_size(1_000_000, 0.0005, info)
        self.assertLessEqual(lots, 0.5)

        lots_tiny = bot.calculate_lot_size(1, 0.0020, info)
        self.assertGreaterEqual(lots_tiny, 0.01)

    def test_sl_tp_uses_atr_when_available(self):
        info = FakeSymbolInfo()
        sl_dist, tp_dist = bot.compute_sl_tp_distance(0.0010, info)
        self.assertAlmostEqual(sl_dist, 0.0010 * bot.CFG["atr_sl_multiplier"])
        self.assertAlmostEqual(tp_dist, 0.0010 * bot.CFG["atr_tp_multiplier"])

    def test_sl_tp_falls_back_without_atr(self):
        info = FakeSymbolInfo()
        sl_dist, _ = bot.compute_sl_tp_distance(0, info)
        pip = bot.get_pip_size(info)
        self.assertAlmostEqual(sl_dist, bot.CFG["fallback_sl_pips"] * pip)


class TestFilters(unittest.TestCase):

    def test_session_filter_disabled_by_default(self):
        self.assertTrue(bot.within_trading_session())

    def test_news_blackout_empty_by_default(self):
        with patch.object(bot, "fetch_economic_calendar", return_value=[]):
            self.assertFalse(bot.in_news_blackout())

    def test_news_blackout_blocks_inside_window(self):
        now = datetime.now()
        bot.CFG["news_blackout_windows"] = [[
            (now - timedelta(minutes=5)).isoformat(),
            (now + timedelta(minutes=5)).isoformat(),
        ]]
        try:
            with patch.object(bot, "fetch_economic_calendar", return_value=[]):
                self.assertTrue(bot.in_news_blackout())
        finally:
            bot.CFG["news_blackout_windows"] = []

    def test_spread_filter(self):
        info = FakeSymbolInfo(spread=10)
        bot.CFG["max_spread_points"] = 30
        self.assertTrue(bot.spread_ok(info))

        info_wide = FakeSymbolInfo(spread=50)
        self.assertFalse(bot.spread_ok(info_wide))


class TestAggregateRiskCap(unittest.TestCase):

    def test_within_budget_when_no_open_positions(self):
        bot.mt5.positions_get = MagicMock(return_value=None)
        balance = 10000
        new_risk = balance * bot.CFG["risk_per_trade"]
        self.assertTrue(bot.within_total_risk_budget(new_risk, balance))

    def test_blocks_when_existing_risk_plus_new_exceeds_cap(self):
        info = FakeSymbolInfo(trade_tick_size=0.00001, trade_tick_value=1.0)
        # A position risking a large chunk of the account already
        big_position = FakePosition(
            price_open=1.1000, sl=1.0000, volume=5.0  # huge SL distance * volume
        )

        bot.mt5.positions_get = MagicMock(return_value=[big_position])
        bot.mt5.symbol_info = MagicMock(return_value=info)

        balance = 10000
        new_risk = balance * bot.CFG["risk_per_trade"]

        self.assertFalse(bot.within_total_risk_budget(new_risk, balance))

        # reset stubs
        bot.mt5.positions_get = MagicMock(return_value=None)


class TestDriftMonitor(unittest.TestCase):

    def test_check_drift_does_not_raise_on_short_history(self):
        bot.check_drift("EURUSD", ["HOLD"] * 3)  # should just no-op

    def test_check_drift_warns_on_high_hold_ratio(self):
        bot.CFG["drift_monitor_window"] = 10
        bot.CFG["drift_hold_warning_ratio"] = 0.8
        signals = ["HOLD"] * 9 + ["BUY"]
        # Should not raise; visual inspection of stdout confirms the warning.
        bot.check_drift("EURUSD", signals)


class TestModelPromotionGate(unittest.TestCase):

    def test_first_model_is_always_set(self):
        ctx = bot.SymbolContext("EURUSD")
        fake_model = object()
        bot.maybe_promote_model(ctx, fake_model, 0.50)
        self.assertIs(ctx.model, fake_model)
        self.assertEqual(ctx.model_metric, 0.50)

    def test_worse_model_is_rejected(self):
        ctx = bot.SymbolContext("EURUSD")
        old_model = object()
        ctx.model, ctx.model_metric = old_model, 0.60
        bot.CFG["model_promotion_tolerance"] = 0.9  # must reach >= 0.54

        bad_model = object()
        bot.maybe_promote_model(ctx, bad_model, 0.40)

        self.assertIs(ctx.model, old_model)  # unchanged
        self.assertEqual(ctx.model_metric, 0.60)

    def test_better_model_is_promoted(self):
        ctx = bot.SymbolContext("EURUSD")
        ctx.model, ctx.model_metric = object(), 0.50

        better_model = object()
        bot.maybe_promote_model(ctx, better_model, 0.65)

        self.assertIs(ctx.model, better_model)
        self.assertEqual(ctx.model_metric, 0.65)


class TestControlState(unittest.TestCase):

    def test_manage_position_skips_when_paused(self):
        bot.CFG["live_trading"] = True
        bot.CONTROL_STATE["paused"] = True

        # Should return early without touching MT5 (no exception, no calls).
        bot.mt5.symbol_info = MagicMock(return_value=None)
        bot.manage_position("EURUSD", "BUY", 0.9, 0.0010)

        bot.CONTROL_STATE["paused"] = False
        bot.CFG["live_trading"] = False


class TestRegimeStrategy(unittest.TestCase):

    def _row(self, **overrides):
        import pandas as pd
        values = {
            "close": 1.1050,
            "rsi": 58.0,
            "regime_ema_fast": 1.1040,
            "regime_ema_slow": 1.1000,
            "regime_adx": 30.0,
            "breakout_high": 1.1030,
            "breakout_low": 1.0900,
        }
        values.update(overrides)
        return pd.DataFrame([values])

    def test_trend_breakout_requires_ai_confirmation(self):
        signal, reason = bot.regime_strategy_signal(self._row(), "BUY", 0.80)
        self.assertEqual(signal, "BUY")
        self.assertEqual(reason, "TREND_BREAKOUT_UP")

    def test_conflicting_ai_signal_is_blocked(self):
        signal, reason = bot.regime_strategy_signal(self._row(), "SELL", 0.80)
        self.assertEqual(signal, "HOLD")
        self.assertIn("AI_CONFIRMATION_FAILED", reason)

    def test_non_trend_regime_is_blocked_by_default(self):
        signal, reason = bot.regime_strategy_signal(self._row(regime_adx=18.0), "BUY", 0.80)
        self.assertEqual(signal, "HOLD")
        self.assertEqual(reason, "NON_TREND_REGIME")

    def test_breakout_level_is_not_current_bar_high(self):
        import pandas as pd
        df = pd.DataFrame({
            "time": pd.date_range("2026-01-01", periods=60, freq="15min"),
            "open": [1.10] * 60,
            "high": [1.101] * 59 + [1.105],
            "low": [1.099] * 60,
            "close": [1.10] * 59 + [1.104],
            "tick_volume": [100] * 60,
        })
        featured = bot.create_features(df)
        self.assertLess(featured.iloc[-1]["breakout_high"], featured.iloc[-1]["high"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
