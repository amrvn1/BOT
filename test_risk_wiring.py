"""Tests that the risk limits and quote check are actually wired into the engine."""
import queue
import types
import unittest
from unittest.mock import MagicMock, patch

import test_bot_engine as base   # installs the MetaTrader5 stub
import bot_engine
from execution_robustness import QuoteFreshness

mt5 = base.mt5_stub
setUpModule, tearDownModule = base.setUpModule, base.tearDownModule
NS = types.SimpleNamespace
INFO = NS(trade_tick_size=0.00001, trade_tick_value=1.0, volume_min=0.01, volume_step=0.01)


class Clock:
    now = 0.0
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class TestQuoteFreshness(unittest.TestCase):
    def check(self, offset_hours, moving):
        clock = Clock()
        start = 1_800_000_000 + offset_hours * 3600
        read = lambda s: NS(time=start + (int(clock.now) if moving else 0))
        return QuoteFreshness(clock=clock, sleep=clock.sleep).is_fresh("EURUSD", read)

    def test_broker_timezone_does_not_matter(self):
        for hours in (-5, 0, 2, 3):
            self.assertTrue(self.check(hours, moving=True))
            self.assertFalse(self.check(hours, moving=False))

    def test_quote_that_stops_moving_goes_stale(self):
        clock = Clock()
        quotes = QuoteFreshness(clock=clock, sleep=clock.sleep)
        self.assertTrue(quotes.is_fresh("EURUSD", lambda s: NS(time=int(clock.now))))
        clock.now += 60
        self.assertFalse(quotes.is_fresh("EURUSD", lambda s: NS(time=1)))


class TestRiskWiring(unittest.TestCase):
    def setUp(self):
        self.eng = bot_engine.BotEngine(config={"symbols": ["EURUSD"]}, event_queue=queue.Queue())
        self.eng.state = {}
        self.account = NS(equity=10000.0, balance=10000.0, margin=0.0)
        self.patches = [
            patch.object(mt5, "account_info", MagicMock(return_value=self.account)),
            patch.object(mt5, "positions_get", MagicMock(return_value=[])),
            patch.object(mt5, "symbol_info", MagicMock(return_value=INFO)),
            patch.object(mt5, "order_calc_margin", MagicMock(return_value=100.0), create=True),
            patch.object(mt5, "history_deals_get", MagicMock(return_value=[]), create=True),
            patch.object(self.eng, "_save_state"),
            patch.object(self.eng, "broadcast_alert"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def apply(self, lots, sl_dist=0.001):
        return self.eng._apply_portfolio_limits(
            "EURUSD", lots, 1.1, sl_dist, True, INFO, self.account)

    def test_weekly_loss_latches_and_disarms(self):
        self.eng._check_daily_loss()
        self.eng.live_trading = True
        self.account.equity = 9400.0
        self.eng._check_weekly_loss(self.account)
        self.assertFalse(self.eng.live_trading)
        self.assertEqual(self.eng._halt_reason(), "weekly loss limit reached")

    def test_kill_switch_closes_positions_and_can_be_reset(self):
        position = NS(magic=self.eng.cfg["magic_number"])
        mt5.positions_get.return_value = [position]
        self.eng.state["peak_equity"] = 10000.0
        self.eng._armed_this_session = True
        self.account.equity = 8900.0
        with patch.object(self.eng, "close_all") as close_all:
            self.eng._check_kill_switch(self.account)
        close_all.assert_called_once()
        self.assertIn("kill switch", self.eng._halt_reason())
        self.assertTrue(self.eng.reset_daily_loss_guard()[0])
        self.assertEqual(self.eng._halt_reason(), "")

    def test_kill_switch_on_failed_orders(self):
        for _ in range(10):
            self.eng._record_entry(failed=True)
        self.eng._check_kill_switch(self.account)
        self.assertIn("orders failed", self.eng._halt_reason())

    def test_losses_hit_at_the_broker_are_counted(self):
        magic = self.eng.cfg["magic_number"]
        def deal(pid, entry, profit, t):
            return NS(position_id=pid, entry=entry, profit=profit, swap=0.0, commission=0.0,
                      time=t, magic=magic)
        mt5.history_deals_get.return_value = [
            deal(1, 0, 0.0, 10), deal(1, 1, -20.0, 20),
            deal(2, 0, 0.0, 30), deal(2, 1, -20.0, 40)]
        self.eng._sync_closed_trades()
        self.eng._sync_closed_trades()   # must not count twice
        self.assertEqual(self.eng.state["consecutive_losses"], [True, True])

    def test_trades_today_counts_only_filled_entries(self):
        self.eng._record_entry(failed=True)
        self.eng._record_entry(failed=False)
        self.assertEqual(self.eng.state["trades_today"], 1)

    def test_leverage_cuts_lots(self):
        # 30x of 10,000 = 300,000; one lot is 110,000 notional
        self.assertEqual(self.apply(5.0, sl_dist=0.0001)[0], 2.72)

    def test_stop_out_distance_rejects(self):
        mt5.order_calc_margin.return_value = 9500.0
        self.assertEqual(self.apply(0.1)[0], 0.0)

    def test_currency_exposure_rejects(self):
        lots, reason = self.apply(1.0, sl_dist=0.012)   # 12% risk against a 10% cap
        self.assertEqual(lots, 0.0)
        self.assertIn("currency exposure", reason)
        self.assertEqual(self.apply(0.1), (0.1, ""))


if __name__ == "__main__":
    unittest.main()
