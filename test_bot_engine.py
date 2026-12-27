"""
test_bot_engine.py — Comprehensive unit tests for BotEngine.
Validates engine lifecycle, safety pre-flight checks, live toggle guards,
event queues, dynamic config updates, and auto-off triggers without requiring MT5.
"""

import sys
import types
import os
import queue
import time
import unittest
from unittest.mock import MagicMock, patch

# ------------------------------------------------------------------
# Stub MT5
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
mt5_stub.TRADE_ACTION_SLTP = 2
mt5_stub.ORDER_TIME_GTC = 0
mt5_stub.ORDER_FILLING_FOK = 0
mt5_stub.ORDER_FILLING_IOC = 1
mt5_stub.ORDER_FILLING_RETURN = 2
mt5_stub.TRADE_RETCODE_INVALID_FILL = 10030
mt5_stub.TRADE_RETCODE_DONE = 10009
mt5_stub.ACCOUNT_TRADE_MODE_DEMO = 0
mt5_stub.ACCOUNT_TRADE_MODE_REAL = 1

mt5_stub.initialize = MagicMock(return_value=True)
mt5_stub.shutdown = MagicMock()
mt5_stub.terminal_info = MagicMock(return_value=object())
mt5_stub.account_info = MagicMock(return_value=None)
mt5_stub.symbols_get = MagicMock(return_value=[])
mt5_stub.symbol_info = MagicMock(return_value=None)
mt5_stub.symbol_info_tick = MagicMock(return_value=None)
mt5_stub.positions_get = MagicMock(return_value=[])
mt5_stub.copy_rates_from_pos = MagicMock(return_value=None)
mt5_stub.order_send = MagicMock(return_value=None)
mt5_stub.last_error = MagicMock(return_value=(0, "ok"))

sys.modules["MetaTrader5"] = mt5_stub

from bot_engine import BotEngine
import app_config
import bot_engine as _bot_engine_mod
import shutil
import tempfile

_ISOLATED = {}


def setUpModule():
    """Redirect every file the engine writes (trade DB, CSV logs, settings, state, models)
    to a throwaway folder, so running the tests can never add fake trades to the real
    %APPDATA%\\MT5AIBot files."""
    tmp = tempfile.mkdtemp(prefix="mt5bot_tests_")
    _ISOLATED["tmp"] = tmp
    names = ("APP_DIR", "SETTINGS_FILE", "STATE_FILE", "TRADE_LOG_FILE", "DRIFT_LOG_FILE",
             "SLIPPAGE_LOG_FILE", "DASHBOARD_FILE", "SQLITE_DB_FILE", "MODELS_ARCHIVE_DIR")
    _ISOLATED["saved"] = []
    for mod in (app_config, _bot_engine_mod):
        for name in names:
            if hasattr(mod, name):
                _ISOLATED["saved"].append((mod, name, getattr(mod, name)))
                old = getattr(mod, name)
                new = os.path.join(tmp, os.path.basename(str(old)) or name)
                setattr(mod, name, new)
    os.makedirs(os.path.join(tmp, "models_archive"), exist_ok=True)


def tearDownModule():
    for mod, name, old in _ISOLATED.get("saved", []):
        setattr(mod, name, old)
    shutil.rmtree(_ISOLATED.get("tmp", ""), ignore_errors=True)


class FakeAccount:
    def __init__(self, trade_mode=0, balance=10000.0, equity=10000.0, trade_allowed=True):
        self.login = 12345678
        self.server = "MetaQuotes-Demo"
        self.currency = "USD"
        self.trade_mode = trade_mode
        self.balance = balance
        self.equity = equity
        self.trade_allowed = trade_allowed


class TestBotEngine(unittest.TestCase):

    def setUp(self):
        self.q = queue.Queue()
        self.engine = BotEngine(config={"symbols": ["EURUSD"], "block_live_on_non_demo": True}, event_queue=self.q)

    def test_default_safety_state(self):
        """Engine must ALWAYS launch with Live Trading OFF and Paused."""
        self.assertFalse(self.engine.live_trading)
        self.assertTrue(self.engine.paused)

    def test_regime_breakout_signal_passes_with_matching_ai(self):
        import pandas as pd
        row = pd.Series({
            "close": 1.1050, "rsi": 58.0, "adx": 30.0,
            "regime_ema_fast": 1.1040, "regime_ema_slow": 1.1000,
            "breakout_high": 1.1030, "breakout_low": 1.0900,
        })
        signal, reason = self.engine._regime_strategy_signal(row, "BUY", 0.80)
        self.assertEqual(signal, "BUY")
        self.assertEqual(reason, "TREND_BREAKOUT_UP")

    def test_regime_breakout_blocks_conflicting_ai(self):
        import pandas as pd
        row = pd.Series({
            "close": 1.1050, "rsi": 58.0, "adx": 30.0,
            "regime_ema_fast": 1.1040, "regime_ema_slow": 1.1000,
            "breakout_high": 1.1030, "breakout_low": 1.0900,
        })
        signal, reason = self.engine._regime_strategy_signal(row, "SELL", 0.80)
        self.assertEqual(signal, "HOLD")
        self.assertIn("AI_CONFIRMATION_FAILED", reason)

    def test_pause_and_resume(self):
        self.engine.resume()
        self.assertFalse(self.engine.paused)
        self.engine.pause()
        self.assertTrue(self.engine.paused)

    def test_reset_daily_loss_guard_sets_new_baseline_without_arming_live(self):
        mt5_stub.account_info.return_value = FakeAccount(equity=9750.0)
        self.engine.state.update({"day": "2026-10-18", "start_equity": 10000.0, "halted": True})

        ok, msg = self.engine.reset_daily_loss_guard()

        self.assertTrue(ok)
        self.assertIn("remains OFF", msg)
        self.assertFalse(self.engine.state["halted"])
        self.assertEqual(self.engine.state["start_equity"], 9750.0)
        self.assertFalse(self.engine.live_trading)

    def test_reset_daily_loss_guard_requires_a_halted_guard(self):
        mt5_stub.account_info.return_value = FakeAccount()
        self.engine.state["halted"] = False

        ok, msg = self.engine.reset_daily_loss_guard()

        self.assertFalse(ok)
        self.assertIn("not currently halted", msg)

    def test_live_toggle_preflight_blocks_when_disconnected(self):
        mt5_stub.terminal_info.return_value = None
        ok, msg = self.engine.set_live(True)
        self.assertFalse(ok)
        self.assertFalse(self.engine.live_trading)
        self.assertIn("Not connected", msg)

    def test_live_toggle_preflight_blocks_on_real_account_when_guarded(self):
        mt5_stub.terminal_info.return_value = object()
        mt5_stub.account_info.return_value = FakeAccount(trade_mode=mt5_stub.ACCOUNT_TRADE_MODE_REAL)

        ok, msg = self.engine.set_live(True)
        self.assertFalse(ok)
        self.assertFalse(self.engine.live_trading)
        self.assertIn("Safety Guard: Account is a REAL/LIVE", msg)

    def test_live_toggle_arms_on_demo_account(self):
        mt5_stub.terminal_info.return_value = object()
        mt5_stub.account_info.return_value = FakeAccount(trade_mode=mt5_stub.ACCOUNT_TRADE_MODE_DEMO)

        ok, msg = self.engine.set_live(True)
        self.assertTrue(ok)
        self.assertTrue(self.engine.live_trading)

        # Turning off requires no pre-flight
        ok_off, _ = self.engine.set_live(False)
        self.assertTrue(ok_off)
        self.assertFalse(self.engine.live_trading)

    def test_add_and_remove_symbol(self):
        with patch("bot_engine.threading.Thread"):
            self.engine.add_symbol("GBPUSD")
        self.assertIn("GBPUSD", self.engine.cfg["symbols"])
        self.assertIn("GBPUSD", self.engine.contexts)

        self.engine.remove_symbol("GBPUSD")
        self.assertNotIn("GBPUSD", self.engine.cfg["symbols"])
        self.assertNotIn("GBPUSD", self.engine.contexts)

    def test_live_config_update(self):
        self.engine.update_config("risk_per_trade", 0.02)
        self.assertEqual(self.engine.cfg["risk_per_trade"], 0.02)

    def test_event_queue_receives_logs(self):
        self.engine._log("Test message", "INFO")
        found = False
        while not self.q.empty():
            ev = self.q.get_nowait()
            if ev.get("type") == "log" and ev.get("message") == "Test message":
                found = True
                break
        self.assertTrue(found)


class TestStrictnessTiers(unittest.TestCase):

    def setUp(self):
        self.q = queue.Queue()
        self.engine = BotEngine(config={"symbols": ["EURUSD"]}, event_queue=self.q)
        self.saved = []
        self.p_save = patch("bot_engine.save_settings", side_effect=lambda cfg: self.saved.append(dict(cfg)) or True)
        self.p_save.start()
        self.addCleanup(self.p_save.stop)

    def test_all_five_tiers_apply_without_error_and_persist(self):
        from bot_engine import STRICTNESS_TIERS
        for tier in (1, 2, 3, 4, 5):
            self.engine.apply_strictness_tier(tier)
            expected = STRICTNESS_TIERS[tier]["settings"]
            for key, value in expected.items():
                self.assertEqual(self.engine.cfg[key], value, f"tier {tier} key {key}")
            self.assertEqual(self.engine.cfg["strictness_tier"], tier)
            self.assertEqual(self.saved[-1]["strictness_tier"], tier)

    def test_tiers_get_progressively_looser_from_5_to_1(self):
        """Sanity check the ordering the user asked for: 1=loosest ... 5=strictest, 4=default."""
        from bot_engine import STRICTNESS_TIERS
        adx = [STRICTNESS_TIERS[t]["settings"]["regime_adx_trend_threshold"] for t in (1, 2, 3, 4, 5)]
        self.assertEqual(adx, sorted(adx))  # strictly non-decreasing 1 -> 5
        conf = [STRICTNESS_TIERS[t]["settings"]["min_confidence"] for t in (1, 2, 3, 4, 5)]
        self.assertEqual(conf, sorted(conf))
        self.assertEqual(STRICTNESS_TIERS[4]["settings"]["regime_adx_trend_threshold"], 25.0)
        self.assertEqual(STRICTNESS_TIERS[4]["settings"]["min_confidence"], 0.55)

    def test_invalid_tier_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.apply_strictness_tier(6)


class TestOrderFailureVisibility(unittest.TestCase):
    """A signal that passes all filters must never fail to trade silently."""

    def setUp(self):
        self.q = queue.Queue()
        self.engine = BotEngine(
            config={"symbols": ["EURUSD"], "auto_off_after_order_failures": 2},
            event_queue=self.q,
        )
        self.engine.live_trading = True
        self.engine.paused = False

        class Info:
            point = 0.00001
            digits = 5
            trade_stops_level = 0
            trade_tick_size = 0.00001
            trade_tick_value = 1.0
            volume_min = 0.01
            volume_max = 100.0
            volume_step = 0.01
        class Tick:
            ask = 1.10500
            bid = 1.10480

        mt5_stub.symbol_info.return_value = Info()
        mt5_stub.symbol_info_tick.return_value = Tick()
        mt5_stub.account_info.return_value = FakeAccount()

    def tearDown(self):
        mt5_stub.symbol_info.return_value = None
        mt5_stub.symbol_info_tick.return_value = None
        mt5_stub.account_info.return_value = None
        mt5_stub.order_send.side_effect = None
        mt5_stub.order_send.return_value = None

    def _drain_logs(self):
        msgs = []
        while not self.q.empty():
            ev = self.q.get_nowait()
            if ev.get("type") == "log":
                msgs.append(ev["message"])
        return msgs

    def test_rejected_order_is_logged_and_emitted_not_silent(self):
        class RejectRes:
            retcode = 10019  # TRADE_RETCODE_NO_MONEY-ish
            comment = "No money"
        mt5_stub.order_send.return_value = RejectRes()

        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)

        logs = self._drain_logs()
        self.assertTrue(any("REJECTED" in m for m in logs), logs)
        self.assertTrue(any("10019" in m for m in logs), logs)
        self.assertEqual(self.engine._consecutive_order_failures, 1)

    def test_auto_off_after_repeated_failures(self):
        class RejectRes:
            retcode = 10019
            comment = "No money"
        mt5_stub.order_send.return_value = RejectRes()

        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        self.assertTrue(self.engine.live_trading)
        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        self.assertFalse(self.engine.live_trading)  # auto-off_after_order_failures=2

    def test_successful_order_resets_failure_counter(self):
        class OkRes:
            retcode = mt5_stub.TRADE_RETCODE_DONE
            comment = "Done"
        self.engine._consecutive_order_failures = 1
        mt5_stub.order_send.return_value = OkRes()

        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        self.assertEqual(self.engine._consecutive_order_failures, 0)

    def test_none_result_from_order_send_is_also_logged(self):
        mt5_stub.order_send.return_value = None
        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        logs = self._drain_logs()
        self.assertTrue(any("REJECTED" in m for m in logs), logs)

    # ---- events the dashboard relies on --------------------------------

    def _events(self, etype):
        out = []
        while not self.q.empty():
            ev = self.q.get_nowait()
            if ev.get("type") == etype:
                out.append(ev)
        return out

    def test_rejected_trade_event_carries_signal_and_retcode(self):
        class RejectRes:
            retcode = 10030
            comment = "Unsupported filling mode"
        mt5_stub.order_send.return_value = RejectRes()
        self.engine._execute_entry("EURUSD", "SELL", 0.80, atr_val=0.0010)
        trades = self._events("trade")
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["action"], "REJECTED")
        self.assertEqual(trades[0]["signal"], "SELL")
        self.assertEqual(trades[0]["retcode"], 10030)

    def test_auto_off_after_failures_notifies_the_ui(self):
        class RejectRes:
            retcode = 10019
            comment = "No money"
        mt5_stub.order_send.return_value = RejectRes()
        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        offs = self._events("auto_off")
        self.assertEqual(len(offs), 1)
        self.assertIn("10019", offs[0]["reason"])

    def test_abort_before_sending_still_emits_rejected_event(self):
        mt5_stub.symbol_info_tick.return_value = None
        self.engine._execute_entry("EURUSD", "BUY", 0.80, atr_val=0.0010)
        trades = self._events("trade")
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["action"], "REJECTED")
        self.assertIsNone(trades[0]["retcode"])

    def test_max_concurrent_positions_is_enforced(self):
        magic = self.engine.cfg["magic_number"]
        self.engine.cfg["max_concurrent_positions"] = 2
        pos = [types.SimpleNamespace(magic=magic, symbol="GBPUSD"), types.SimpleNamespace(magic=magic, symbol="USDJPY")]
        mt5_stub.positions_get.return_value = pos
        try:
            with patch.object(self.engine, "_in_news_blackout", return_value=False), \
                 patch.object(self.engine, "_check_loss_cooldown", return_value=False), \
                 patch.object(self.engine, "_within_session", return_value=True):
                ok, reason = self.engine._evaluate_entry_filters("EURUSD", "BUY", 0.90)
        finally:
            mt5_stub.positions_get.return_value = None
        self.assertFalse(ok)
        self.assertIn("max concurrent positions", reason)


class TestMarginCap(unittest.TestCase):
    """Risk-based sizing explodes with tight stops; lots must be capped to the free-margin budget."""

    def setUp(self):
        self.q = queue.Queue()
        self.engine = BotEngine(config={"symbols": ["USDJPY"], "max_margin_use_pct": 0.25}, event_queue=self.q)
        self.engine.live_trading = True
        self.engine.paused = False
        self.info = types.SimpleNamespace(
            point=0.001, digits=3, trade_stops_level=0, trade_tick_size=0.001, trade_tick_value=0.63,
            volume_min=0.01, volume_max=500.0, volume_step=0.01)
        self.account = types.SimpleNamespace(balance=100000.0, margin_free=100000.0, equity=100000.0)
        mt5_stub.symbol_info.return_value = self.info
        mt5_stub.symbol_info_tick.return_value = types.SimpleNamespace(ask=158.338, bid=158.330)
        mt5_stub.account_info.return_value = self.account
        mt5_stub.order_calc_margin = MagicMock(side_effect=lambda t, sym, lots, price: lots * 5000.0)

    def tearDown(self):
        mt5_stub.symbol_info.return_value = None
        mt5_stub.symbol_info_tick.return_value = None
        mt5_stub.account_info.return_value = None
        mt5_stub.order_send.side_effect = None
        mt5_stub.order_send.return_value = None
        if hasattr(mt5_stub, "order_calc_margin"):
            del mt5_stub.order_calc_margin

    def test_oversized_lots_are_cut_to_margin_budget(self):
        lots, note = self.engine._cap_lots_to_margin("USDJPY", True, 40.48, 158.338, self.info, self.account)
        self.assertEqual(lots, 5.0)                 # 25% of 100,000 free = 25,000 / 5,000 per lot
        self.assertIn("40.48", note)

    def test_lots_within_budget_are_untouched(self):
        lots, note = self.engine._cap_lots_to_margin("USDJPY", True, 3.0, 158.338, self.info, self.account)
        self.assertEqual((lots, note), (3.0, ""))

    def test_returns_zero_when_even_min_lot_does_not_fit(self):
        mt5_stub.order_calc_margin = MagicMock(side_effect=lambda t, sym, lots, price: lots * 1e9)
        lots, note = self.engine._cap_lots_to_margin("USDJPY", True, 1.0, 158.338, self.info, self.account)
        self.assertEqual(lots, 0.0)
        self.assertIn("minimum lot", note)

    def test_no_margin_data_leaves_lots_to_the_broker(self):
        self.account.margin_free = 0
        lots, note = self.engine._cap_lots_to_margin("USDJPY", True, 40.48, 158.338, self.info, self.account)
        self.assertEqual((lots, note), (40.48, ""))

    def test_entry_sends_the_capped_volume(self):
        sent = []
        def fake_send(req):
            sent.append(req["volume"])
            return types.SimpleNamespace(retcode=10009, comment="done")
        mt5_stub.order_send.side_effect = fake_send
        # tight stop (6.4 pips): ATR * 1.5 = 0.064  ->  risk sizing wants ~25+ lots
        self.engine._execute_entry("USDJPY", "BUY", 0.9, atr_val=0.064 / 1.5)
        self.assertEqual(len(sent), 1)
        self.assertLessEqual(sent[0], 5.0)
        self.assertGreater(sent[0], 0)

    def test_retcode_hint_for_no_money(self):
        from bot_engine import RETCODE_HINTS
        self.assertIn("margin", RETCODE_HINTS[10019])


class TestOrderAutoAdjust(unittest.TestCase):
    """The bot adjusts rejected orders so the broker accepts them, without ever adding risk."""

    def setUp(self):
        self.eng = BotEngine.__new__(BotEngine)
        self.eng.cfg = {"order_max_retries": 4, "order_retry_delay_sec": 0, "auto_adjust_orders": True,
                        "order_deviation": 20, "order_max_deviation": 50, "order_max_chase_frac_of_sl": 0.25}
        self.eng._log = MagicMock()
        self.info = types.SimpleNamespace(point=0.00001, digits=5, trade_stops_level=100, volume_min=0.01,
                                          volume_max=100.0, volume_step=0.01, filling_mode=2)
        mt5_stub.symbol_info = MagicMock(return_value=self.info)
        self.sent = []

    def tearDown(self):
        mt5_stub.symbol_info = MagicMock(return_value=None)
        mt5_stub.symbol_info_tick = MagicMock(return_value=None)
        mt5_stub.order_send = MagicMock(return_value=None)

    def _script(self, codes):
        """order_send answers with the given retcodes in order, recording a copy of each request."""
        it = iter(codes)
        def fake(req):
            self.sent.append(dict(req))
            return types.SimpleNamespace(retcode=next(it), comment="x")
        mt5_stub.order_send = MagicMock(side_effect=fake)

    @staticmethod
    def _req(**kw):
        r = {"action": 1, "symbol": "EURUSD", "volume": 1.0, "type": 0, "price": 1.10000,
             "sl": 1.09900, "tp": 1.10200, "deviation": 20}
        r.update(kw)
        return r

    def test_requote_refreshes_price_shifts_stops_and_widens_deviation(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10010, bid=1.10000))
        self._script([10004, 10009])
        res = self.eng._send_order_with_retry(self._req(), "EURUSD")
        self.assertEqual(res.retcode, 10009)
        second = self.sent[-1]
        self.assertAlmostEqual(second["price"], 1.10010)
        self.assertAlmostEqual(second["sl"], 1.09910)        # same 100-point distance as before
        self.assertAlmostEqual(second["tp"], 1.10210)
        self.assertEqual(second["deviation"], 25)            # doubled, capped at 25% of the stop distance

    def test_does_not_chase_a_price_that_ran_away(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10060, bid=1.10050))
        self._script([10004, 10009])
        res = self.eng._send_order_with_retry(self._req(), "EURUSD")   # +60 pts vs 25% of 100 = 25
        self.assertEqual(res.retcode, 10004)
        self.assertEqual(len(self.sent), 1)                            # gave up, no second order

    def test_favourable_price_move_is_accepted(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.09980, bid=1.09970))
        self._script([10004, 10009])
        res = self.eng._send_order_with_retry(self._req(), "EURUSD")
        self.assertEqual(res.retcode, 10009)

    def test_invalid_stops_are_widened_and_lots_cut_to_keep_risk(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10000, bid=1.09990))
        self._script([10016, 10009])
        req = self._req(sl=1.09970, tp=1.10040, volume=2.0)       # 30-point SL, 100-point broker minimum
        res = self.eng._send_order_with_retry(req, "EURUSD")
        self.assertEqual(res.retcode, 10009)
        second = self.sent[-1]
        sl_dist = 1.10000 - second["sl"]
        self.assertGreaterEqual(sl_dist, 0.00100 + 0.00010)       # min stop + spread
        self.assertAlmostEqual(second["volume"] * sl_dist, 2.0 * 0.00030, delta=0.00001)  # same money at risk
        self.assertLess(second["volume"], 2.0)

    def test_widening_is_skipped_if_it_would_need_less_than_min_lot(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10000, bid=1.09990))
        self._script([10016, 10009])
        res = self.eng._send_order_with_retry(self._req(sl=1.09970, tp=1.10040, volume=0.01), "EURUSD")
        self.assertEqual(res.retcode, 10016)
        self.assertEqual(len(self.sent), 1)

    def test_no_money_halves_the_volume(self):
        self._script([10019, 10009])
        res = self.eng._send_order_with_retry(self._req(volume=4.0), "EURUSD")
        self.assertEqual(res.retcode, 10009)
        self.assertEqual(self.sent[-1]["volume"], 2.0)

    def test_invalid_volume_is_snapped_to_broker_step(self):
        self._script([10014, 10009])
        res = self.eng._send_order_with_retry(self._req(volume=1.2345), "EURUSD")
        self.assertEqual(res.retcode, 10009)
        self.assertEqual(self.sent[-1]["volume"], 1.23)

    def test_unfixable_errors_are_returned_immediately(self):
        for code in (10018, 10017, 10027):       # market closed / trading disabled / AutoTrading off
            self.sent.clear()
            self._script([code, 10009])
            res = self.eng._send_order_with_retry(self._req(), "EURUSD")
            self.assertEqual(res.retcode, code)
            self.assertEqual(len(self.sent), 1)

    def test_switch_off_only_refreshes_price(self):
        self.eng.cfg["auto_adjust_orders"] = False
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10010, bid=1.10000))
        self._script([10004, 10009])
        self.eng._send_order_with_retry(self._req(), "EURUSD")
        second = self.sent[-1]
        self.assertAlmostEqual(second["price"], 1.10010)
        self.assertAlmostEqual(second["sl"], 1.09900)        # untouched
        self.assertEqual(second["deviation"], 20)            # untouched

    def test_close_orders_never_get_stops_added(self):
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10010, bid=1.10000))
        self._script([10004, 10009])
        close_req = {"action": 1, "symbol": "EURUSD", "volume": 1.0, "type": 1, "position": 123,
                     "price": 1.10000, "deviation": 20}
        self.eng._send_order_with_retry(close_req, "EURUSD")
        self.assertNotIn("sl", self.sent[-1])
        self.assertNotIn("tp", self.sent[-1])

    def test_first_attempt_stop_clears_min_distance_plus_spread(self):
        """Entry SL must be >= broker minimum + spread, otherwise the first order is rejected."""
        eng = BotEngine(config={"symbols": ["EURUSD"]}, event_queue=queue.Queue())
        eng.live_trading = True
        eng.paused = False
        info = types.SimpleNamespace(point=0.00001, digits=5, trade_stops_level=100, trade_tick_size=0.00001,
                                     trade_tick_value=1.0, volume_min=0.01, volume_max=100.0, volume_step=0.01,
                                     filling_mode=2)
        mt5_stub.symbol_info = MagicMock(return_value=info)
        mt5_stub.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=1.10010, bid=1.10000))
        mt5_stub.account_info = MagicMock(return_value=types.SimpleNamespace(balance=10000.0, margin_free=10000.0, equity=10000.0))
        mt5_stub.order_send = MagicMock(side_effect=lambda r: (self.sent.append(dict(r)) or types.SimpleNamespace(retcode=10009, comment="ok")))
        eng._execute_entry("EURUSD", "BUY", 0.9, atr_val=0.00010)      # ATR*1.5 = 15 points: far too tight
        sl_dist_from_bid = 1.10000 - self.sent[-1]["sl"]
        self.assertGreaterEqual(round(sl_dist_from_bid, 5), 0.00100)
        mt5_stub.account_info = MagicMock(return_value=None)


class TestStrategyGateConfig(unittest.TestCase):
    """The Entry Strictness presets must really change the breakout / EMA gate."""

    @staticmethod
    def _frame(n=160):
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(7)
        close = 1.10 + np.cumsum(rng.normal(0, 0.0002, n))
        return pd.DataFrame({
            "time": pd.date_range("2026-01-01", periods=n, freq="min"),
            "open": close, "close": close,
            "high": close + abs(rng.normal(0, 0.0001, n)),
            "low": close - abs(rng.normal(0, 0.0001, n)),
            "tick_volume": rng.integers(50, 200, n),
        })

    def test_breakout_lookback_is_honoured(self):
        from feature_pipeline import create_features
        df = self._frame()
        a = create_features(df, None, "M1", breakout_lookback=5)
        b = create_features(df, None, "M1", breakout_lookback=20)
        self.assertAlmostEqual(a["breakout_high"].iloc[-1], df["high"].iloc[-6:-1].max())
        self.assertAlmostEqual(b["breakout_high"].iloc[-1], df["high"].iloc[-21:-1].max())
        self.assertNotEqual(a["breakout_high"].iloc[-1], b["breakout_high"].iloc[-1])

    def test_regime_emas_are_honoured(self):
        from feature_pipeline import create_features
        df = self._frame()
        a = create_features(df, None, "M1", ema_fast=5, ema_slow=30)
        expected = df["close"].ewm(span=5, adjust=False).mean().iloc[-1]
        self.assertAlmostEqual(a["regime_ema_fast"].iloc[-1], expected)

    def test_default_values_are_unchanged(self):
        from feature_pipeline import create_features
        df = self._frame()
        d = create_features(df, None, "M15")
        self.assertAlmostEqual(d["breakout_high"].iloc[-1], df["high"].iloc[-21:-1].max())

    def test_engine_passes_config_into_pipeline(self):
        eng = BotEngine.__new__(BotEngine)
        eng.cfg = {"timeframe": "M1", "breakout_lookback": 10, "regime_ema_fast": 12, "regime_ema_slow": 50}
        eng._get_higher_timeframe_data = lambda symbol: None
        with patch.object(_bot_engine_mod, "create_features", return_value="ok") as cf:
            eng._create_features("df", "EURUSD")
        kwargs = cf.call_args.kwargs
        self.assertEqual((kwargs["breakout_lookback"], kwargs["ema_fast"], kwargs["ema_slow"]), (10, 12, 50))

    def _detail_engine(self, **cfg):
        eng = BotEngine.__new__(BotEngine)
        eng.cfg = {"regime_adx_trend_threshold": 15.0, "breakout_lookback": 10,
                   "strategy_mode": "regime_hybrid", "enable_mean_reversion_regime": False, **cfg}
        return eng

    def test_detail_explains_flat_market(self):
        row = {"adx": 11.2, "close": 1.1, "regime_ema_fast": 1.1, "regime_ema_slow": 1.1,
               "breakout_high": 1.101, "breakout_low": 1.099}
        text = self._detail_engine()._signal_detail("EURUSD", row)
        self.assertIn("ADX 11.2 < 15", text)
        self.assertIn("range trading OFF", text)

    def test_detail_gives_breakout_level_in_uptrend(self):
        row = {"adx": 30.0, "close": 1.10000, "regime_ema_fast": 1.1002, "regime_ema_slow": 1.0990,
               "breakout_high": 1.10120, "breakout_low": 1.09800}
        text = self._detail_engine()._signal_detail("EURUSD", row)
        self.assertIn("needs close > 1.10120", text)
        self.assertIn("10-candle high", text)

    def test_detail_is_empty_when_data_missing(self):
        row = {"adx": float("nan"), "close": 1.1, "regime_ema_fast": 1.1, "regime_ema_slow": 1.1,
               "breakout_high": 1.1, "breakout_low": 1.1}
        self.assertEqual(self._detail_engine()._signal_detail("EURUSD", row), "")


class TestTimeframeSwitch(unittest.TestCase):
    """Timeframe selector: live switch, persistence, and stale-model protection."""

    def setUp(self):
        import numpy as np
        self.np = np
        self.q = queue.Queue()
        self.engine = BotEngine(config={"symbols": ["EURUSD"], "timeframe": "M15"}, event_queue=self.q)
        self.saved = []
        self.p_save = patch("bot_engine.save_settings", side_effect=lambda cfg: self.saved.append(dict(cfg)) or True)
        self.p_save.start()
        self.p_model = patch.object(BotEngine, "_save_model_versioned", lambda *a, **k: None)
        self.p_model.start()

    def tearDown(self):
        self.p_save.stop()
        self.p_model.stop()
        mt5_stub.copy_rates_from_pos.side_effect = None
        mt5_stub.copy_rates_from_pos.return_value = None

    def _fake_rates(self, n=1500):
        np = self.np
        rng = np.random.default_rng(1)
        close = 1.10 + np.cumsum(rng.normal(0, 0.0004, n))
        dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                 ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
        arr = np.zeros(n, dtype=dtype)
        arr["time"] = 1_700_000_000 + np.arange(n) * 900
        arr["close"] = close
        arr["open"] = close - rng.normal(0, 0.0001, n)
        arr["high"] = close + abs(rng.normal(0, 0.0003, n))
        arr["low"] = close - abs(rng.normal(0, 0.0003, n))
        arr["tick_volume"] = rng.integers(50, 500, n)
        return arr

    def test_change_persists_and_reports_model_count(self):
        with patch("bot_engine.threading.Thread") as fake_thread:
            n = self.engine.change_timeframe("H1")
        self.assertEqual(n, 1)
        self.assertEqual(self.engine.cfg["timeframe"], "H1")
        self.assertEqual(self.saved[-1]["timeframe"], "H1")
        fake_thread.return_value.start.assert_called_once()

    def test_same_timeframe_is_noop(self):
        self.assertEqual(self.engine.change_timeframe("M15"), 0)
        self.assertEqual(self.saved, [])

    def test_invalid_timeframe_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.change_timeframe("M2")
        self.assertEqual(self.engine.cfg["timeframe"], "M15")

    def test_old_model_dropped_immediately(self):
        ctx = self.engine.contexts["EURUSD"]
        ctx.model, ctx.model_metric, ctx.model_timeframe = object(), 0.99, "M15"
        with patch("bot_engine.threading.Thread"):
            self.engine.change_timeframe("H4")
        self.assertIsNone(ctx.model)
        self.assertIsNone(ctx.model_metric)

    def test_new_timeframe_model_replaces_stronger_old_model(self):
        """A higher-F1 M15 model must NOT survive a switch to H1."""
        mt5_stub.copy_rates_from_pos.return_value = self._fake_rates()
        ctx = self.engine.contexts["EURUSD"]
        ctx.model, ctx.model_metric, ctx.model_timeframe = object(), 0.99, "M15"
        with patch("bot_engine.threading.Thread"):   # skip auto-thread; train explicitly below
            self.engine.change_timeframe("H1")
        self.engine._train_symbol_async("EURUSD")
        self.assertIsNotNone(ctx.model)
        self.assertEqual(ctx.model_timeframe, "H1")
        self.assertLess(ctx.model_metric, 0.99)

    def test_training_uses_pinned_timeframe_and_discards_stale_result(self):
        """If the timeframe flips mid-training, the finished model is discarded."""
        ctx = self.engine.contexts["EURUSD"]
        rates = self._fake_rates()
        calls = []

        def rates_side_effect(sym, tf, start, count):
            calls.append(tf)
            self.engine.cfg["timeframe"] = "H4"    # user switches while data is being fetched
            return rates
        mt5_stub.copy_rates_from_pos.side_effect = rates_side_effect

        with patch("bot_engine.threading.Thread") as fake_thread:
            self.engine._train_symbol_async("EURUSD")
        self.assertEqual(calls[0], mt5_stub.TIMEFRAME_M15)   # trained on the pinned old tf...
        self.assertIsNone(ctx.model)                         # ...but result was discarded
        fake_thread.assert_called()                          # and a retrain for the new tf was scheduled
        fake_thread.return_value.start.assert_called()

    def test_reset_style_switch_back_to_m15(self):
        with patch("bot_engine.threading.Thread"):
            self.engine.change_timeframe("D1")
            self.engine.change_timeframe("M15")
        self.assertEqual(self.engine.cfg["timeframe"], "M15")

class TestFillingMode(unittest.TestCase):
    """Orders must carry a broker-supported type_filling; retcode 10030 must fall through to the next mode."""

    def _engine(self):
        eng = BotEngine.__new__(BotEngine)
        eng.cfg = {"order_max_retries": 3, "order_retry_delay_sec": 0}
        eng._log = MagicMock()
        return eng

    def test_sets_filling_from_symbol_flags_and_falls_back_on_10030(self):
        eng = self._engine()
        seen = []

        def fake_send(req):
            seen.append(req["type_filling"])
            code = 10009 if req["type_filling"] == mt5_stub.ORDER_FILLING_FOK else 10030
            return types.SimpleNamespace(retcode=code, comment="x")

        with patch.object(mt5_stub, "symbol_info", create=True, return_value=types.SimpleNamespace(filling_mode=2)), \
             patch.object(mt5_stub, "order_send", create=True, side_effect=fake_send):
            res = eng._send_order_with_retry({"action": 1, "type": 0, "symbol": "EURUSD"}, "EURUSD")

        self.assertEqual(res.retcode, 10009)
        self.assertEqual(seen[0], mt5_stub.ORDER_FILLING_IOC)  # broker-advertised mode tried first
        self.assertIn(mt5_stub.ORDER_FILLING_FOK, seen)         # then fell through on 10030

    def test_sltp_requests_are_left_untouched(self):
        eng = self._engine()
        req = {"action": 2, "symbol": "EURUSD"}
        with patch.object(mt5_stub, "order_send", create=True, return_value=types.SimpleNamespace(retcode=10009, comment="")):
            eng._send_order_with_retry(req, "EURUSD")
        self.assertNotIn("type_filling", req)


class TestHTFTrainingHistory(unittest.TestCase):
    """Training on 10,000 M15 bars must fetch enough completed H1 history to keep ~10,000 rows minus warm-up."""

    @staticmethod
    def _make_rates(n, start_ts, step_sec, seed=11):
        import numpy as np
        rng = np.random.default_rng(seed)
        close = 1.10 + np.cumsum(rng.normal(0, 0.00035, n))
        dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                 ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
        arr = np.zeros(n, dtype=dtype)
        arr["time"] = start_ts + np.arange(n) * step_sec
        arr["close"] = close
        arr["open"] = np.r_[close[0], close[:-1]]
        arr["high"] = np.maximum(arr["open"], close) + abs(rng.normal(0.0001, 0.0002, n))
        arr["low"] = np.minimum(arr["open"], close) - abs(rng.normal(0.0001, 0.0002, n))
        arr["tick_volume"] = rng.integers(100, 800, n)
        return arr

    def test_10000_m15_bars_retain_nearly_all_rows_and_log_counts(self):
        q = queue.Queue()
        eng = BotEngine(
            config={
                "symbols": ["EURUSD"],
                "timeframe": "M15",
                "mtf_confirmation_timeframe": "H1",
                "bars": 10000,
                "enable_ensemble": False,
            },
            event_queue=q,
        )
        m15_start = 1_700_000_000
        m15_rates = self._make_rates(10000, m15_start, 900, seed=11)
        # Provide H1 history ending at the same time as M15, starting 400 hours earlier
        h1_rates = self._make_rates(2900, m15_start - 400 * 3600, 3600, seed=12)
        h1_counts = []

        def fake_copy_rates(sym, tf, start_pos, count):
            if tf == mt5_stub.TIMEFRAME_M15:
                return m15_rates[-count:] if start_pos == 0 else m15_rates[-(count + start_pos):-start_pos]
            if tf == mt5_stub.TIMEFRAME_H1:
                h1_counts.append(count)
                if start_pos == 0:
                    return h1_rates[-count:]
                return h1_rates[-(count + start_pos):-start_pos]
            return None

        mt5_stub.copy_rates_from_pos.side_effect = fake_copy_rates
        try:
            with patch.object(BotEngine, "_save_model_versioned", lambda *a, **k: None):
                eng._train_symbol_async("EURUSD")
        finally:
            mt5_stub.copy_rates_from_pos.side_effect = None
            mt5_stub.copy_rates_from_pos.return_value = None

        ctx = eng.contexts["EURUSD"]
        self.assertIsNotNone(ctx.prepared_df)
        self.assertTrue(h1_counts, "Expected H1 history fetch")
        self.assertGreaterEqual(h1_counts[0], 2700)
        self.assertGreater(len(ctx.prepared_df), 9900)

        logs = []
        while not q.empty():
            ev = q.get_nowait()
            if ev.get("type") == "log":
                logs.append(ev["message"])
        self.assertTrue(
            any("10000" in m and str(len(ctx.prepared_df)) in m and "usable" in m.lower() for m in logs),
            f"Expected training log reporting requested vs usable rows, got: {logs}",
        )

    def test_htf_history_count_scales_with_base_window_and_warmup(self):
        eng = BotEngine(
            config={"symbols": ["EURUSD"], "timeframe": "M15", "mtf_confirmation_timeframe": "H1", "bars": 10000, "mtf_ema_slow": 200},
            event_queue=queue.Queue(),
        )
        self.assertEqual(eng._htf_history_count("M15", "H1", 10000), 2750)
        self.assertEqual(eng._htf_history_count("M5", "H1", 10000), 1084)
        self.assertEqual(eng._htf_history_count("M15", "H4", 10000), 875)


class TestExecutionRobustness(unittest.TestCase):
    def setUp(self):
        self.eng = BotEngine(config={
            "symbols": ["EURUSD"],
            "timeframe": "M5",
            "bars": 500,
            "live_trading": False,
        }, event_queue=queue.Queue())

    def test_incremental_cache_reuses_and_appends_bars(self):
        from execution_robustness import IncrementalBarCache

        cache = IncrementalBarCache(max_bars=4)
        cache.update("EURUSD", "M5", [
            {"time": 1, "close": 1.100},
            {"time": 2, "close": 1.101},
        ])
        cache.update("EURUSD", "M5", [
            {"time": 2, "close": 1.102},
            {"time": 3, "close": 1.103},
        ])
        bars = cache.get("EURUSD", "M5")
        self.assertEqual([b["time"] for b in bars], [1, 2, 3])
        self.assertEqual(bars[-1]["close"], 1.103)

    def test_stale_tick_is_rejected(self):
        from execution_robustness import tick_is_fresh

        now = 1_700_000_100
        tick = types.SimpleNamespace(time=1_700_000_050)
        self.assertTrue(tick_is_fresh(tick, now, max_age_sec=60))
        self.assertFalse(tick_is_fresh(tick, now, max_age_sec=10))

    def test_spread_gate_rejects_wide_live_spread(self):
        from execution_robustness import live_spread_allowed

        info = types.SimpleNamespace(spread=40)
        self.assertTrue(live_spread_allowed(info, 50))
        self.assertFalse(live_spread_allowed(info, 30))

    def test_partial_and_done_fills_are_distinguishable(self):
        from execution_robustness import classify_fill

        self.assertEqual(classify_fill(10009, 1.0, 0.5), "PARTIAL")
        self.assertEqual(classify_fill(10009, 1.0, 1.0), "FULL")
        self.assertEqual(classify_fill(10030, 1.0, 0.0), "REJECTED")

    def test_fetch_failure_keeps_existing_cache(self):
        from execution_robustness import merge_fetched_bars

        old = [{"time": 1, "close": 1.10}]
        self.assertEqual(merge_fetched_bars(old, None), old)

    def test_market_limit_and_stop_order_types_are_distinct(self):
        from execution_robustness import classify_order_type

        self.assertEqual(classify_order_type("MARKET_BUY"), "market")
        self.assertEqual(classify_order_type("LIMIT_BUY"), "limit")
        self.assertEqual(classify_order_type("STOP_BUY"), "stop")
        self.assertEqual(classify_order_type("STOP_LOSS"), "stop_loss")

    def test_confirmed_bar_entry_is_next_executable_bar(self):
        from execution_robustness import confirmed_bar_entry

        self.assertEqual(
            confirmed_bar_entry(signal_close=1.10000, next_open=1.10020, bid=1.10015, ask=1.10025, side="BUY"),
            1.10025,
        )
        self.assertEqual(
            confirmed_bar_entry(signal_close=1.10000, next_open=1.09980, bid=1.09975, ask=1.09985, side="SELL"),
            1.09975,
        )


class TestRiskLayer(unittest.TestCase):
    def setUp(self):
        self.eng = BotEngine(config={
            "symbols": ["EURUSD"],
            "risk_per_trade": 0.01,
            "max_daily_loss_pct": 0.03,
            "max_weekly_loss_pct": 0.05,
            "max_trades_per_day": 5,
            "consecutive_loss_limit": 3,
            "max_currency_exposure_pct": 0.10,
            "max_total_risk_pct": 0.05,
            "kill_switch_drawdown_pct": 0.10,
            "kill_switch_error_rate": 0.50,
        }, event_queue=queue.Queue())

    def test_daily_limit_blocks_at_exact_boundary(self):
        self.assertTrue(self.eng.loss_limit_reached(
            opening_equity=10000.0, current_equity=9700.0,
            limit_fraction=0.03,
        ))
        self.assertFalse(self.eng.loss_limit_reached(
            opening_equity=10000.0, current_equity=9701.0,
            limit_fraction=0.03,
        ))

    def test_weekly_limit_blocks_at_boundary(self):
        self.assertTrue(self.eng.loss_limit_reached(
            10000.0, 9500.0, 0.05
        ))

    def test_trade_count_limit_blocks_at_and_above_limit(self):
        self.assertTrue(self.eng.trade_count_limit_reached(5, 5))
        self.assertTrue(self.eng.trade_count_limit_reached(6, 5))
        self.assertFalse(self.eng.trade_count_limit_reached(4, 5))

    def test_consecutive_loss_circuit_breaker(self):
        self.assertTrue(self.eng.consecutive_loss_limit_reached(
            [True, True, True], 3
        ))
        self.assertFalse(self.eng.consecutive_loss_limit_reached(
            [True, False, True], 3
        ))

    def test_currency_exposure_and_total_risk_boundaries(self):
        exposure = {"EUR": 0.04, "USD": 0.04}
        self.assertFalse(self.eng.currency_exposure_limit_reached(exposure, 0.10))
        exposure["EUR"] = 0.10
        self.assertTrue(self.eng.currency_exposure_limit_reached(exposure, 0.10))
        self.assertTrue(self.eng.total_risk_limit_reached(0.05, 0.05))
        self.assertFalse(self.eng.total_risk_limit_reached(0.049, 0.05))

    def test_kill_switch_trips_on_drawdown_or_error_rate(self):
        self.assertTrue(self.eng.kill_switch_reached(
            drawdown_fraction=0.10,
            error_rate=0.10,
            drawdown_limit=0.10,
            error_limit=0.50,
        ))
        self.assertTrue(self.eng.kill_switch_reached(
            drawdown_fraction=0.02,
            error_rate=0.50,
            drawdown_limit=0.10,
            error_limit=0.50,
        ))
        self.assertFalse(self.eng.kill_switch_reached(
            drawdown_fraction=0.099,
            error_rate=0.49,
            drawdown_limit=0.10,
            error_limit=0.50,
        ))

    def test_leverage_check_blocks_above_limit(self):
        from risk_layer import leverage_limit_reached

        self.assertTrue(leverage_limit_reached(notional=120000.0, equity=10000.0, max_leverage=10.0))
        self.assertFalse(leverage_limit_reached(notional=100000.0, equity=10000.0, max_leverage=10.0))

    def test_stop_out_distance_and_margin_check_boundaries(self):
        from risk_layer import stop_out_distance_ok

        self.assertTrue(stop_out_distance_ok(equity=10000.0, used_margin=8000.0, stop_out_level=0.10))
        self.assertFalse(stop_out_distance_ok(equity=10000.0, used_margin=9001.0, stop_out_level=0.10))

    def test_offline_kelly_cross_check_is_capped(self):
        from risk_layer import kelly_fraction

        raw = kelly_fraction(0.60, 2.0)
        capped = min(raw, 0.01)
        self.assertAlmostEqual(raw, 0.40)
        self.assertEqual(capped, 0.01)


if __name__ == "__main__":
    unittest.main()
