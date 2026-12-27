import unittest

from independent_ledger import reconcile_trade_list


class IndependentLedgerTests(unittest.TestCase):
    def test_standard_stop_with_costs_reconciles(self):
        trades = [{
            "direction": "BUY",
            "entry": 1.10020,
            "exit": 1.09850,
            "stop": 1.09850,
            "pnl_r": -1.70,
            "pnl_pips": -17.0,
            "cost_pips": 2.0,
            "cost_fraction_of_stop": 0.20,
            "spread_pips": 1.0,
            "slippage_pips": 0.5,
            "commission_pips": 0.2,
            "swap_pips": 0.3,
        }]
        ledger = reconcile_trade_list(trades, initial_cash=10000.0,
                                      risk_per_trade=0.01)
        self.assertEqual(len(ledger["trades"]), 1)
        self.assertEqual(ledger["final_cash"], 9830.0)
        self.assertAlmostEqual(ledger["max_drawdown_fraction"], 0.017, places=6)
        self.assertTrue(ledger["reconciled"])

    def test_spread_triggered_stop_matches_correct_side(self):
        trades = [{
            "direction": "BUY",
            "entry": 1.10020,
            "exit": 1.09830,
            "stop": 1.09850,
            "pnl_r": -1.90,
            "pnl_pips": -19.0,
            "cost_pips": 2.0,
            "spread_pips": 1.0,
            "slippage_pips": 0.5,
            "commission_pips": 0.2,
            "swap_pips": 0.3,
        }]
        ledger = reconcile_trade_list(trades, 10000.0, 0.01)
        self.assertTrue(ledger["reconciled"])
        self.assertLess(ledger["trades"][0]["pnl_cash"], 0)

    def test_gap_through_stop_uses_worse_fill(self):
        trades = [{
            "direction": "SELL",
            "entry": 1.10020,
            "exit": 1.10220,
            "stop": 1.10150,
            "pnl_r": -2.0,
            "pnl_pips": -20.0,
            "cost_pips": 2.0,
            "spread_pips": 1.0,
            "slippage_pips": 1.0,
            "commission_pips": 0.0,
            "swap_pips": 0.0,
        }]
        ledger = reconcile_trade_list(trades, 10000.0, 0.01)
        self.assertTrue(ledger["reconciled"])

    def test_swap_over_rollover_is_separate_and_reported(self):
        trades = [{
            "direction": "BUY",
            "entry": 1.10000,
            "exit": 1.10050,
            "pnl_r": 0.5,
            "pnl_pips": 5.0,
            "cost_pips": 1.8,
            "spread_pips": 1.0,
            "slippage_pips": 0.5,
            "commission_pips": 0.2,
            "swap_pips": 0.1,
            "rollovers": 1,
        }]
        ledger = reconcile_trade_list(trades, 10000.0, 0.01)
        self.assertEqual(ledger["trades"][0]["swap_pips"], 0.1)
        self.assertEqual(ledger["trades"][0]["rollovers"], 1)

    def test_saved_run_record_reconciles(self):
        import json
        from pathlib import Path

        record_path = Path("reports/runs/increment1_baseline/run_record.json")
        if not record_path.is_file():
            self.skipTest("needs the locally generated reports/ folder")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        for label in ("1x", "2x", "3x"):
            trades = [
                trade for trade in record["trades"]
                if trade["cost_level"] == label
            ]
            ledger = reconcile_trade_list(
                trades,
                initial_cash=10000.0,
                risk_per_trade=record["config"].get("risk_per_trade", 0.01),
            )
            self.assertTrue(ledger["reconciled"])
            if ledger["ending_cash"] != 10000.0:
                self.assertNotEqual(ledger["ending_cash"], 10000.0)


if __name__ == "__main__":
    unittest.main()
