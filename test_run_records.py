import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from backtester import load_ohlcv_csv, run_cost_stress
from run_records import (
    config_hash,
    create_run_record,
    replay_run_record,
)


class RunRecordTests(unittest.TestCase):
    def setUp(self):
        from test_evaluate import _trend_bars

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_path = self.root / "EURUSD_M15.csv"
        _trend_bars(n=1400, seed=21).to_csv(self.data_path, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_record_contains_hashes_config_seeds_and_trade_list(self):
        record = create_run_record(
            output_dir=self.root / "runs",
            data_path=self.data_path,
            symbol="EURUSD",
            config={
                "walk_forward_folds": 2,
                "walk_forward_test_size": 250,
                "walk_forward_min_train_size": 500,
                "enable_ensemble": False,
                "spread_cost_pips_estimate": 1.5,
                "slippage_pips": 0.2,
                "fill_mode": "conservative",
            },
            cost_multipliers=(1, 2, 3),
            seeds={"python": 42, "numpy": 42},
            run_name="test-run",
        )
        self.assertTrue(record["input"]["sha256"])
        self.assertTrue(record["config_hash"])
        self.assertTrue(record["code_version"])
        self.assertIn("cost_model", record)
        self.assertIn("seeds", record)
        self.assertIn("trades", record)

    def test_changing_config_changes_hash_and_replay_is_exact(self):
        base = {
            "walk_forward_folds": 2,
            "walk_forward_test_size": 250,
            "walk_forward_min_train_size": 500,
            "enable_ensemble": False,
            "spread_cost_pips_estimate": 1.5,
            "slippage_pips": 0.2,
            "fill_mode": "conservative",
        }
        changed = dict(base)
        changed["slippage_pips"] = 0.3
        self.assertNotEqual(config_hash(base), config_hash(changed))

        record = create_run_record(
            output_dir=self.root / "runs",
            data_path=self.data_path,
            symbol="EURUSD",
            config=base,
            cost_multipliers=(1, 2, 3),
            seeds={"python": 42, "numpy": 42},
            run_name="replay-test",
        )
        replay = replay_run_record(record["_record_path"])
        self.assertEqual(replay["trades"], record["trades"])
        self.assertEqual(replay["metrics"], record["metrics"])

    def test_replay_does_not_read_original_input_path(self):
        record = create_run_record(
            output_dir=self.root / "runs",
            data_path=self.data_path,
            symbol="EURUSD",
            config={
                "walk_forward_folds": 2,
                "walk_forward_test_size": 250,
                "walk_forward_min_train_size": 500,
                "enable_ensemble": False,
                "spread_cost_pips_estimate": 1.5,
                "slippage_pips": 0.2,
            },
            cost_multipliers=(1, 2, 3),
            seeds={"python": 42, "numpy": 42},
        )
        frozen = Path(record["input"]["frozen_copy"])
        self.assertTrue(frozen.is_file())
        self.data_path.unlink()
        replay = replay_run_record(record["_record_path"])
        self.assertIn("levels", replay["raw"])


if __name__ == "__main__":
    unittest.main()
