import unittest

import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.reporter import Reporter
from smc_trader.stats_validator import StatsValidator


def long_position(qty=2, stage_tp=1):
    return {
        "direction": "LONG",
        "qty": qty,
        "entry_price": 100.0,
        "sl1": 90.0,
        "sl2": 80.0,
        "initial_sl": 90.0,
        "tp1": 110.0,
        "tp2": 130.0,
        "stage_sl": 1,
        "stage_tp": stage_tp,
        "signal_level": 1,
        "entry_time": pd.Timestamp("2026-01-01 09:00"),
    }


class BacktesterRegressionTests(unittest.TestCase):
    def test_one_lot_two_stage_exits_fully_without_runner(self):
        bt = Backtester(sl_mode="two_stage", tp_mode="two_stage")
        position = long_position(qty=1)
        bt._trigger_position_at_price(position, 110.0, pd.Timestamp("2026-01-01"))

        self.assertEqual(position["qty"], 0)
        self.assertEqual(position["stage_tp"], 1)
        self.assertEqual([(trade["exit_type"], trade["qty"]) for trade in bt.trades], [("TP_Full", 1)])

        bt.reset()
        position = long_position(qty=1)
        bt._trigger_position_at_price(position, 90.0, pd.Timestamp("2026-01-01"))
        self.assertEqual(position["qty"], 0)
        self.assertEqual(position["stage_sl"], 1)
        self.assertEqual([(trade["exit_type"], trade["qty"]) for trade in bt.trades], [("SL_Full", 1)])

    def test_bearish_path_hits_tp_then_breakeven_runner_stop(self):
        bt = Backtester(sl_mode="single", tp_mode="two_stage")
        bt.positions = [long_position(qty=2)]

        # A bearish bar uses O->H->L->C: TP1 is reached before the low revisits
        # the newly moved breakeven stop.
        bt._process_bar_path(100.0, 110.0, 99.0, 99.0, pd.Timestamp("2026-01-01"))

        self.assertFalse(bt.positions)
        self.assertEqual(
            [(trade["exit_type"], trade["exit_price"], trade["qty"]) for trade in bt.trades],
            [("TP1", 110.0, 1), ("SL_Full", 100.0, 1)],
        )

    def test_limit_order_cannot_take_profit_before_it_fills(self):
        bt = Backtester(sl_mode="single", tp_mode="two_stage")
        bt.pending_orders = [
            bt._create_order("LONG", 2, 100.0, 80.0, 80.0, 110.0, 130.0, 1, pd.Timestamp("2026-01-01"))
        ]

        # Bearish path is 105->115->99->100. TP1 was reached before the buy
        # limit fills on the downward leg, so there is no TP trade.
        bt._process_bar_path(105.0, 115.0, 99.0, 100.0, pd.Timestamp("2026-01-01"))

        self.assertEqual(bt.trades, [])
        self.assertEqual(len(bt.positions), 1)
        self.assertEqual(bt.positions[0]["entry_price"], 100.0)

    def test_final_bar_is_matched_and_remaining_lot_is_eod_settled(self):
        df = self._signal_frame(
            opens=[100.0, 100.0],
            highs=[101.0, 140.0],
            lows=[99.0, 90.0],
            closes=[100.0, 150.0],
        )
        bt = Backtester(entry_mode="market", sl_mode="single", tp_mode="two_stage")
        trades, _ = bt.run(df)

        self.assertEqual([(trade["exit_type"], trade["qty"]) for trade in trades], [("TP1", 1), ("EOD", 1)])
        self.assertEqual(bt.positions, [])
        self.assertEqual(bt.pending_orders, [])

    def test_addon_merges_runner_with_weighted_entry_and_restarts_stage_one(self):
        bt = Backtester(sl_mode="single", tp_mode="two_stage")
        position = long_position(qty=1, stage_tp=2)
        position["sl1"] = position["sl2"] = 100.0
        addon = bt._create_order("LONG", 1, 120.0, 100.0, 100.0, 140.0, 180.0, 2, pd.Timestamp("2026-01-01"))

        bt._merge_addon_into_position(position, 120.0, addon)

        self.assertEqual(position["qty"], 2)
        self.assertEqual(position["entry_price"], 110.0)
        self.assertEqual(position["stage_tp"], 1)
        self.assertEqual(position["stage_sl"], 1)
        self.assertEqual(position["tp1"], 140.0)

    def test_mcpt_accepts_backtester_trade_schema_and_costs(self):
        bt = Backtester(point_value=30.0, slippage=1.5, commission=7.0)
        position = long_position(qty=2)
        bt._close_qty(position, 110.0, 2, "TP_Full", pd.Timestamp("2026-01-01"))

        result = StatsValidator(point_value=30.0, slippage=1.5, commission=7.0).run_mcpt(bt.trades, num_permutations=4)
        self.assertEqual(result["real_profit"], round(bt.trades[0]["pnl"], 1))
        self.assertEqual(len(result["distribution"]), 4)

    def test_reporter_labels_every_exit_type(self):
        self.assertEqual(Reporter.format_exit_type("TP1"), ("部分停利 (TP1)", "tp"))
        self.assertEqual(Reporter.format_exit_type("SL_Full"), ("停損 (SL)", "sl"))
        self.assertEqual(Reporter.format_exit_type("Runner_Rev"), ("Runner 反轉出場", "reverse"))
        self.assertEqual(Reporter.format_exit_type("EOD"), ("期末強制平倉 (EOD)", "eod"))

    @staticmethod
    def _signal_frame(opens, highs, lows, closes):
        size = len(opens)
        return pd.DataFrame(
            {
                "ts": pd.date_range("2026-01-01 09:30:00", periods=size, freq="min"),
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "mss_bullish": [True] + [False] * (size - 1),
                "mss_bearish": [False] * size,
                "cisd_bullish": [False] * size,
                "cisd_bearish": [False] * size,
                "sweep_low": [False] * size,
                "sweep_high": [False] * size,
                "trend_5m": ["BULLISH"] * size,
                "is_volatile": [True] * size,
                "bullish_ob_low": [90.0] * size,
                "bullish_ob_high": [100.0] * size,
                "leg_low_1m": [90.0] * size,
                "confirmed_sl_1m": [90.0] * size,
            }
        )


if __name__ == "__main__":
    unittest.main()
