import unittest
from types import SimpleNamespace

from instrument import (
    MT5SymbolInfoProvider,
    InstrumentInfo,
    calculate_position_size,
)


class InstrumentTests(unittest.TestCase):
    def test_mockable_symbol_info_reads_mtx_fields(self):
        raw = SimpleNamespace(
            name="EURUSD",
            point=0.00001,
            digits=5,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_stops_level=20,
            trade_freeze_level=10,
        )
        provider = MT5SymbolInfoProvider(lambda symbol: raw)
        info = provider.get("EURUSD")
        self.assertEqual(info.pip_size, 0.0001)
        self.assertEqual(info.contract_size, 100000.0)
        self.assertEqual(info.stops_level, 20)
        self.assertEqual(info.freeze_level, 10)

    def test_position_size_matches_independent_tick_value_formula(self):
        cases = [
            ("EURUSD", 0.00001, 5, 0.00001, 1.0, 100000.0, 0.0005),
            ("USDJPY", 0.001, 3, 0.001, 0.0063, 100000.0, 0.05),
            ("XAUUSD", 0.01, 2, 0.01, 1.0, 100.0, 5.0),
            ("US500", 0.1, 1, 0.1, 1.0, 1.0, 20.0),
        ]
        for name, point, digits, tick_size, tick_value, contract, stop in cases:
            info = InstrumentInfo(
                name=name,
                point=point,
                digits=digits,
                tick_size=tick_size,
                tick_value=tick_value,
                contract_size=contract,
                volume_min=0.01,
                volume_max=1000.0,
                volume_step=0.01,
                stops_level=0,
                freeze_level=0,
            )
            lots = calculate_position_size(10000.0, 0.01, stop, info)
            loss_per_lot = (stop / tick_size) * tick_value
            independent = 100.0 / loss_per_lot
            if name == "USDJPY":
                self.assertAlmostEqual(lots, independent, delta=0.01)
            else:
                self.assertAlmostEqual(lots, independent, places=6)

    def test_volume_limits_and_step_are_respected(self):
        info = InstrumentInfo(
            name="EURUSD",
            point=0.00001,
            digits=5,
            tick_size=0.00001,
            tick_value=1.0,
            contract_size=100000.0,
            volume_min=0.10,
            volume_max=2.50,
            volume_step=0.05,
            stops_level=20,
            freeze_level=10,
        )
        lots = calculate_position_size(100000.0, 0.01, 0.0001, info)
        self.assertEqual(lots, 2.5)
        self.assertEqual(calculate_position_size(100.0, 0.01, 100.0, info), 0.1)


if __name__ == "__main__":
    unittest.main()
