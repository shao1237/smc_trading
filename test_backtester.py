import unittest
from unittest.mock import patch

import numpy as np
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

    def test_futures_tax_deducted_and_recorded(self):
        bt = Backtester(point_value=50.0, slippage=2.0, commission=20.0, tax_rate=0.00002)
        pos = long_position(qty=2)
        pos["entry_price"] = 25000.0
        pos["position_id"] = 1
        bt._close_qty(pos, 25100.0, 2, "TP_Full", pd.Timestamp("2026-01-01 09:05"))

        trade = bt.trades[0]
        expected_tax = round(25000.0 * 50.0 * 2 * 0.00002) + round(25100.0 * 50.0 * 2 * 0.00002)
        expected_comm = 2.0 * 20.0 * 2
        expected_pnl = (100.0 - 4.0) * 50.0 * 2 - (expected_comm + expected_tax)
        self.assertEqual(trade["tax_cost"], expected_tax)
        self.assertEqual(trade["commission_cost"], expected_comm)
        self.assertEqual(trade["trading_cost"], expected_comm + expected_tax)
        self.assertEqual(trade["position_id"], 1)
        self.assertEqual(trade["pnl"], expected_pnl)

    def test_parent_position_metrics_aggregation_in_reporter(self):
        trades = [
            {"position_id": 1, "pnl": 1000.0, "exit_type": "TP1", "exit_time": pd.Timestamp("2026-01-01 09:10"), "balance_after": 1001000.0},
            {"position_id": 1, "pnl": 500.0, "exit_type": "Runner_Rev", "exit_time": pd.Timestamp("2026-01-01 09:20"), "balance_after": 1001500.0},
            {"position_id": 2, "pnl": 1000.0, "exit_type": "TP1", "exit_time": pd.Timestamp("2026-01-02 09:10"), "balance_after": 1002500.0},
            {"position_id": 2, "pnl": -1500.0, "exit_type": "SL_Full", "exit_time": pd.Timestamp("2026-01-02 09:20"), "balance_after": 1001000.0},
        ]
        eq = [{"ts": pd.Timestamp("2026-01-01 09:00"), "equity": 1000000.0}] + [
            {"ts": t["exit_time"], "equity": t["balance_after"]} for t in trades
        ]
        metrics = Reporter().calculate_metrics(trades, eq, 1000000.0)
        self.assertEqual(metrics["total_trades"], 2)
        self.assertEqual(metrics["total_legs"], 4)
        self.assertEqual(metrics["total_wins"], 1)
        self.assertEqual(metrics["total_losses"], 1)
        self.assertEqual(metrics["win_rate"], 50.0)

    def test_reverse_ohlc_intrabar_path_hits_stop_before_tp(self):
        # Bearish bar (C <= O): 'ohlc' goes O->H->L->C (TP1 then breakeven),
        # while 'reverse_ohlc' goes O->L->H->C (hits SL_Full at 90 first).
        bt_std = Backtester(sl_mode="single", tp_mode="two_stage", intrabar_path="ohlc")
        bt_std.positions = [long_position(qty=2)]
        bt_std._process_bar_path(100.0, 112.0, 90.0, 92.0, pd.Timestamp("2026-01-01 09:05"))
        self.assertEqual([(t["exit_type"], t["exit_price"]) for t in bt_std.trades], [("TP1", 110.0), ("SL_Full", 100.0)])

        bt_rev = Backtester(sl_mode="single", tp_mode="two_stage", intrabar_path="reverse_ohlc")
        bt_rev.positions = [long_position(qty=2)]
        bt_rev._process_bar_path(100.0, 112.0, 90.0, 92.0, pd.Timestamp("2026-01-01 09:05"))
        self.assertEqual([(t["exit_type"], t["exit_price"], t["qty"]) for t in bt_rev.trades], [("SL_Full", 90.0, 2)])

    def test_star_rating_and_addon_guards(self):
        # Bar 0: 1* sweep_low opens 2 lots at bar 1 open (100)
        # Bar 1: 3* cisd_bullish adds 1 lot at bar 2 open (105) -> qty=3, addon_count=1
        # Bar 2: 2* mss_bullish must be blocked (addon_count==1 & max_position_lots==3)
        df = pd.DataFrame({
            "ts": pd.date_range("2026-01-01 09:30:00", periods=5, freq="min"),
            "open": [100.0, 100.0, 105.0, 106.0, 106.0],
            "high": [101.0, 106.0, 107.0, 107.0, 107.0],
            "low": [99.0, 99.0, 104.0, 105.0, 105.0],
            "close": [100.0, 105.0, 106.0, 106.0, 106.0],
            "mss_bullish": [False, False, True, False, False],
            "mss_bearish": [False] * 5,
            "cisd_bullish": [False, True, False, False, False],
            "cisd_bearish": [False] * 5,
            "sweep_low": [True, False, False, False, False],
            "sweep_high": [False] * 5,
            "trend_5m": ["BULLISH"] * 5,
            "is_volatile": [True] * 5,
            "bullish_ob_low": [80.0, 85.0, 86.0, 86.0, 86.0],
            "bullish_ob_high": [100.0] * 5,
            "leg_low_1m": [80.0] * 5,
            "confirmed_sl_1m": [80.0] * 5,
        })
        bt = Backtester(entry_mode="market", sl_mode="single", tp_mode="two_stage", add_on_mode=True, max_position_lots=3, min_signal_level=1)
        trades, _ = bt.run(df)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_type"], "EOD")
        self.assertEqual(trades[0]["qty"], 3)

        # Projected weighted-avg SL distance > max_sl_points must block add-on
        df_wide = df.copy()
        df_wide.loc[0, "open"] = 200.0
        df_wide.loc[1, "open"] = 200.0
        df_wide.loc[1, "bullish_ob_low"] = 70.0  # projected_entry=(200*2+105)/3=168.33, 168.33-70=98.33 > 80
        bt_wide = Backtester(entry_mode="market", sl_mode="single", tp_mode="two_stage", add_on_mode=True, max_sl_points=80.0, min_signal_level=1)
        trades_wide, _ = bt_wide.run(df_wide)
        self.assertEqual(trades_wide[0]["qty"], 2)

    def test_walk_forward_uses_real_backtester_and_mcpt_groups_parent(self):
        periods = 400
        ts = pd.date_range("2026-01-01 09:00:00", periods=periods, freq="min")
        prices = 20000.0 + np.sin(np.linspace(0, 24 * np.pi, periods)) * 120.0
        df = pd.DataFrame({
            "ts": ts,
            "open": prices,
            "high": prices + 15.0,
            "low": prices - 15.0,
            "close": prices + 5.0,
            "volume": np.full(periods, 100.0),
        })
        sv = StatsValidator(point_value=50.0, slippage=2.0, commission=20.0)
        wfa = sv.run_walk_forward(
            df,
            num_folds=3,
            backtester_kwargs={"entry_mode": "market", "time_filter": False, "isq_mode": False},
            tp1_candidates=[2.0],
            rr_candidates=[3.5, 4.8],
        )
        self.assertIn("folds", wfa)
        self.assertGreater(len(wfa["folds"]), 0)
        self.assertIn("best_tp1_rr", wfa["folds"][0])
        self.assertIn("best_rr", wfa["folds"][0])

        # MCPT & Bootstrap parent grouping with tax_cost
        bt = Backtester(point_value=50.0, slippage=2.0, commission=20.0, tax_rate=0.00002, tp_mode="two_stage")
        pos = long_position(qty=2)
        pos["position_id"] = 7
        pos["entry_price"] = 20000.0
        pos["tp1"] = 20020.0
        bt._trigger_position_at_price(pos, 20020.0, pd.Timestamp("2026-01-01 09:05"))
        bt._close_qty(pos, 20010.0, 1, "Runner_Rev", pd.Timestamp("2026-01-01 09:10"))

        mcpt = sv.run_mcpt(bt.trades, num_permutations=10)
        boot = sv.run_bootstrap_ci(bt.trades, num_bootstrap=20)
        expected_total = sum(t["pnl"] for t in bt.trades)
        self.assertEqual(mcpt["real_profit"], round(expected_total, 1))
        self.assertEqual(boot["mean_pnl"], round(expected_total, 1))
        self.assertEqual(sv.run_bonferroni(0.01)["num_tests"], 64)

    def test_min_signal_level_filters_sweep_and_records_entry_metadata(self):
        df = pd.DataFrame({
            "ts": pd.date_range("2026-01-01 09:30:00", periods=5, freq="min"),
            "open": [100.0, 100.0, 102.0, 103.0, 104.0],
            "high": [101.0, 103.0, 104.0, 105.0, 105.0],
            "low": [99.0, 99.0, 101.0, 102.0, 103.0],
            "close": [100.0, 102.0, 103.0, 104.0, 104.0],
            "mss_bullish": [False, True, False, False, False],
            "mss_bearish": [False] * 5,
            "cisd_bullish": [False, False, False, False, False],
            "cisd_bearish": [False] * 5,
            "sweep_low": [True, False, False, False, False],
            "sweep_high": [False] * 5,
            "trend_5m": ["BULLISH"] * 5,
            "is_volatile": [True] * 5,
            "bullish_ob_low": [80.0] * 5,
            "bullish_ob_high": [100.0] * 5,
            "leg_low_1m": [80.0] * 5,
            "confirmed_sl_1m": [80.0] * 5,
        })
        bt_all = Backtester(entry_mode="market", add_on_mode=False, min_signal_level=1)
        tr_all, _ = bt_all.run(df)
        self.assertEqual(tr_all[0]["entry_type"], "Sweep")
        self.assertEqual(tr_all[0]["signal_level"], 1)

        bt_no_sweep = Backtester(entry_mode="market", add_on_mode=False, min_signal_level=2)
        tr_no_sweep, _ = bt_no_sweep.run(df)
        self.assertEqual(tr_no_sweep[0]["entry_type"], "MSS")
        self.assertEqual(tr_no_sweep[0]["signal_level"], 2)

    def test_default_parameters_match_plan_b(self):
        bt = Backtester()
        self.assertEqual(bt.default_rr, 3.0)
        self.assertEqual(bt.tp1_rr, 2.0)
        self.assertEqual(bt.max_pending_bars, 20)
        self.assertEqual(bt.min_sl_points, 20.0)
        self.assertEqual(bt.max_sl_points, 110.0)
        self.assertIs(bt.time_filter, True)
        self.assertEqual(bt.entry_mode, "limit")
        self.assertEqual(bt.sl_mode, "two_stage")
        self.assertEqual(bt.tp_mode, "single")
        self.assertIs(bt.isq_mode, False)
        self.assertIs(bt.add_on_mode, False)
        self.assertEqual(bt.min_signal_level, 2)
        self.assertEqual(bt.max_position_lots, 3)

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

    def test_walk_forward_single_tp_mode_deduplicates_tp1_grid(self):
        ts = pd.date_range("2026-07-06 09:00:00", periods=120, freq="1min")
        base = 20000.0 + np.sin(np.arange(120) / 6.0) * 30.0
        df_1m = pd.DataFrame({
            "ts": ts, "open": base, "high": base + 5.0, "low": base - 5.0, "close": base + 1.0, "volume": 500,
        })
        call_count = 0
        orig_run = Backtester.run

        def spy_run(bt_self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_run(bt_self, *args, **kwargs)

        validator = StatsValidator()
        with patch.object(Backtester, "run", spy_run):
            res = validator.run_walk_forward(
                df_1m,
                num_folds=2,
                backtester_kwargs={"tp_mode": "single"},
                tp1_candidates=[1.5, 2.0, 3.0],
                rr_candidates=[2.5, 3.0],
            )
        # single 模式下 tp1_grid 縮減為 1 個值：每個 fold 只需 1*2 (IS) + 1 (OOS) = 3 次，2 folds 共 6 次（而非 14 次）
        self.assertEqual(len(res["folds"]), 2)
        self.assertEqual(call_count, 6)


if __name__ == "__main__":
    unittest.main()
