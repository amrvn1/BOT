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


if __name__ == "__main__":
    unittest.main(verbosity=2)
