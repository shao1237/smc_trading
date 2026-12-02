import datetime
import json
import logging
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import shioaji as sj

import smc_trader.config as _cfg
from smc_trader.logger import AnsiStripFormatter
from smc_trader.monitor import LiveMonitor
from smc_trader.telegram_sender import flush_telegram_queue, send_telegram_notification


def _make_shioaji_monitor(tmp_dir: str, **kwargs) -> LiveMonitor:
    """建立不連線、使用臨時隔離餘額檔與快取檔的 LiveMonitor 實例。"""
    bal_path = os.path.join(tmp_dir, f"balance_{kwargs.get('mode', 'shioaji')}.json")
    cache_path = os.path.join(tmp_dir, "rolling_cache.csv")
    with patch.object(LiveMonitor, "_init_history", return_value=None):
        mon = LiveMonitor(
            mode=kwargs.pop("mode", "shioaji"),
            api_key="test_key",
            secret_key="test_secret",
            balance_file=bal_path,
            rolling_cache_file=cache_path,
            **kwargs,
        )
    mon.history_1m = []
    return mon


class TestContractResolutionAndNoFallback(unittest.TestCase):
    """(a) MXFR1 合約解析嚴禁退回 TXF，且 shioaji 失敗不可靜默退回 mock。"""

    def test_reject_txf_and_resolve_mxf(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp)

            # 只有 TXF 合約時必須回傳 None（不可退回 TXF）
            api_only_txf = SimpleNamespace(
                Contracts=SimpleNamespace(
                    Futures={"TXF": {"TXFR1": SimpleNamespace(code="TXFR1", name="大台近月")}}
                )
            )
            self.assertIsNone(mon._resolve_contract(api_only_txf, "MXFR1"))
            with self.assertRaises(ValueError):
                mon._resolve_contract(api_only_txf, "TXFR1")

            # 有 MXFR1 時正確取得 MXFR1
            mxf_contract = SimpleNamespace(code="MXFR1", name="微台指近月")
            api_with_mxf = SimpleNamespace(
                Contracts=SimpleNamespace(
                    Futures={
                        "TXF": {"TXFR1": SimpleNamespace(code="TXFR1", name="大台近月")},
                        "MXF": {"MXFR1": mxf_contract},
                    }
                )
            )
            resolved = mon._resolve_contract(api_with_mxf, "MXFR1")
            self.assertIs(resolved, mxf_contract)

    def test_shioaji_run_does_not_fallback_to_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp)
            with patch.object(mon, "_run_shioaji", side_effect=RuntimeError("login timeout")), \
                 patch.object(mon, "_run_mock") as mock_runner:
                with self.assertRaises(RuntimeError):
                    mon.run()
                mock_runner.assert_not_called()
                self.assertEqual(mon.mode, "shioaji")


class TestOrderStateMachineAndCallbacks(unittest.TestCase):
    """(b)(c) FuturesOrder 拒單處理、亂序成交區分與部分成交防超平。"""

    def test_futures_order_rejection_clears_phantom_entry_unlocks_close_and_rolls_back_addon(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, entry_mode="market")
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")

            # 1. 初倉 0 成交被拒單 -> 清除 active_position（不留幽靈部位）
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22000.0,
                "sl": 21950.0,
                "tp1": 22100.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 0,
                "entry_fill_value": 0.0,
            }
            mon._on_order_callback(
                sj.OrderState.FuturesOrder,
                {"order": {"action": "Buy", "id": "ord1"}, "status": {"status": "Failed"}, "operation": {"op_msg": "margin"}},
            )
            self.assertIsNone(mon.active_position)

            # 2. 平倉單被非同步取消/拒單 -> 立即解除 pending_close 與 sl1_hit
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22000.0,
                "real_entry_price": 22000.0,
                "sl": 21950.0,
                "sl2": 21920.0,
                "sl1_hit": True,
                "tp1": 22100.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 2,
                "entry_fill_value": 44000.0,
                "pending_close": {
                    "req_lots": 1,
                    "filled_lots": 0,
                    "total_value": 0.0,
                    "stage_type": "SL1",
                    "reason": "test",
                    "ordno": "close1",
                },
            }
            mon._on_order_callback(
                sj.OrderState.FuturesOrder,
                {"order": {"action": "Sell", "id": "close1"}, "status": {"status": "Cancelled"}},
            )
            self.assertIsNotNone(mon.active_position)
            self.assertNotIn("pending_close", mon.active_position)
            self.assertFalse(mon.active_position["sl1_hit"])

            # 3. 加碼單被拒單 -> 完整回滾 _pre_addon_snapshot
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22000.0,
                "real_entry_price": 22000.0,
                "sl": 21950.0,
                "sl2": 21950.0,
                "sl1_hit": False,
                "tp1": 22100.0,
                "tp2": 22240.0,
                "stage": 2,
                "remaining_lots": 1,
                "signal_level": 1,
                "lots": 2,
                "entry_filled_lots": 1,
                "entry_fill_value": 22000.0,
                "addon_count": 0,
            }
            mon.api.Order.return_value = MagicMock()
            mon.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="addon1"))
            mon._add_on_position("LONG", "2★ MSS", 22020.0, 21980.0, 22100.0, "2026-09-18 09:30:00")
            self.assertEqual(mon.active_position["sl"], 21980.0)
            self.assertEqual(mon.active_position["stage"], 1)

            mon._on_order_callback(
                sj.OrderState.FuturesOrder,
                {"order": {"action": "Buy", "id": "addon1"}, "status": {"status": "Failed"}},
            )
            self.assertEqual(mon.active_position["sl"], 21950.0)
            self.assertEqual(mon.active_position["stage"], 2)
            self.assertEqual(mon.active_position["remaining_lots"], 1)
            self.assertEqual(mon.active_position["signal_level"], 1)
            self.assertNotIn("pending_addon", mon.active_position)

    def test_out_of_order_entry_fill_during_pending_close_and_partial_fill_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, entry_mode="market")
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")
            mon.api.Order.return_value = MagicMock()
            mon.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="close_ord"))

            # 目標 2 口多單但只先成交 1 口 (entry_filled_lots=1)
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22000.0,
                "real_entry_price": 22000.0,
                "sl": 21950.0,
                "tp1": 22100.0,
                "stage": 1,
                "lots": 2,
                "target_lots": 2,
                "entry_filled_lots": 1,
                "entry_fill_value": 22000.0,
                "entry_notice_sent": True,
                "entry_trade": SimpleNamespace(order=SimpleNamespace(id="entry_ord")),
            }

            # 請求平 2 口時必須鉗制為實得 1 口，避免反向超賣變裸空
            ok = mon._send_close_order(2, "SL", "停損")
            self.assertTrue(ok)
            self.assertEqual(mon.active_position["pending_close"]["req_lots"], 1)
            mon.api.cancel_order.assert_called_once()

            # 在 pending_close 等待平倉回報期間，遲到的第 2 口「買進」成交抵達 -> 應累計入開倉基準而非平倉！
            mon._on_order_callback(
                sj.OrderState.FuturesDeal,
                {"action": "Buy", "price": 22010.0, "quantity": 1},
            )
            self.assertIsNotNone(mon.active_position)
            self.assertIn("pending_close", mon.active_position)
            self.assertEqual(mon.active_position["pending_close"]["filled_lots"], 0)
            self.assertEqual(mon.active_position["entry_filled_lots"], 2)
            self.assertAlmostEqual(mon.active_position["real_entry_price"], 22005.0)

            # 真正的平倉賣出 1 口成交抵達 -> 結算並清空部位
            mon._on_order_callback(
                sj.OrderState.FuturesDeal,
                {"action": "Sell", "price": 21950.0, "quantity": 1},
            )
            self.assertIsNone(mon.active_position)

    def test_sl1_then_addon_preserves_exact_remaining_lots(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, entry_mode="market", sl_mode="two_stage")
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")
            mon.api.Order.return_value = MagicMock()
            mon.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="addon_after_sl1"))

            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22000.0,
                "real_entry_price": 22000.0,
                "sl": 21970.0,
                "sl2": 21940.0,
                "sl1_hit": True,
                "tp1": 22060.0,
                "stage": 1,
                "remaining_lots": 1,
                "signal_level": 1,
                "lots": 2,
                "entry_filled_lots": 1,
                "entry_fill_value": 22000.0,
                "addon_count": 0,
                "entry_notice_sent": True,
            }
            mon._add_on_position("LONG", "2★ MSS", 21990.0, 21950.0, 22070.0, "2026-09-18 09:40:00")
            mon._on_order_callback(
                sj.OrderState.FuturesDeal,
                {"action": "Buy", "price": 21990.0, "quantity": 1},
            )
            # 1 (remaining after SL1) + 1 (add-on) = 2 lots，不可膨脹為 3 口
            self.assertEqual(mon.active_position["lots"], 2)
            self.assertNotIn("remaining_lots", mon.active_position)
            self.assertFalse(mon.active_position["sl1_hit"])


class TestSessionFlushAndTimestampNormalization(unittest.TestCase):
    """(d) 04:59 / 13:44 休市強制收線不延遲至開盤誤下單、bar-START 正規化與試撮過濾。"""

    def test_off_hours_flushes_0459_bar_and_filters_simtrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, time_filter=False)
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")

            # 04:59:15 與 04:59:45 兩筆 Tick 合成 04:59:00 bar-START K 線
            mon._process_new_tick(22000.0, 5, datetime.datetime(2026, 9, 18, 4, 59, 15))
            mon._process_new_tick(22005.0, 8, datetime.datetime(2026, 9, 18, 4, 59, 45))
            self.assertIsNotNone(mon.current_bar_1m)
            self.assertEqual(mon.current_bar_1m["ts"], datetime.datetime(2026, 9, 18, 4, 59, 0))
            self.assertEqual(mon.current_bar_1m["volume"], 13)

            # 進入 05:00 休市強制收線 -> 立即歸檔 04:59:00，不得保留至 08:45
            mon._flush_current_bar_on_session_close(datetime.datetime(2026, 9, 18, 5, 0, 0), allow_isq=True)
            self.assertIsNone(mon.current_bar_1m)
            self.assertEqual(mon.history_1m[-1]["ts"], datetime.datetime(2026, 9, 18, 4, 59, 0))

            # 08:45 開盤第一筆 Tick 直接開啟 08:45:00 新棒，不會觸發 04:59 滯留訊號分析
            with patch.object(mon, "_analyze_and_print_state") as analyze_mock:
                mon._process_new_tick(22100.0, 10, datetime.datetime(2026, 9, 18, 8, 45, 2))
                analyze_mock.assert_not_called()
                self.assertEqual(mon.current_bar_1m["ts"], datetime.datetime(2026, 9, 18, 8, 45, 0))

    def test_1345_session_close_triggers_isq_without_new_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, isq_mode=True)
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")
            mon.api.Order.return_value = MagicMock()
            mon.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="isq_close"))

            mon._process_new_tick(22000.0, 3, datetime.datetime(2026, 9, 18, 13, 44, 20))
            mon.pending_entry_order = {
                "direction": "LONG",
                "entry_price": 21980.0,
                "lots": 2,
                "trade": MagicMock(),
            }
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 22010.0,
                "sl": 21950.0,
                "tp1": 22130.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 2,
                "entry_fill_value": 44020.0,
            }

            with patch.object(mon, "_analyze_and_print_state") as analyze_mock:
                mon._flush_current_bar_on_session_close(datetime.datetime(2026, 9, 18, 13, 45, 0), allow_isq=True)
                analyze_mock.assert_not_called()
            self.assertIsNone(mon.current_bar_1m)
            self.assertEqual(mon.history_1m[-1]["ts"], datetime.datetime(2026, 9, 18, 13, 44, 0))
            self.assertIsNone(mon.pending_entry_order)
            self.assertIn("pending_close", mon.active_position)


class TestBrokerReconciliation(unittest.TestCase):
    """(e) _reconcile_broker_positions 開機與重連恢復孤兒部位及清理過期狀態。"""

    def test_reconcile_recovers_orphan_position_and_clears_stale_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp)
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")
            mon.api = MagicMock()
            mon.api.futopt_account = SimpleNamespace(account_id="fut1")
            mon.api.list_positions.return_value = [
                SimpleNamespace(code="MXFI6", direction="Buy", quantity=2, price=22100.0),
            ]

            self.assertIsNone(mon.active_position)
            mon._reconcile_broker_positions()
            self.assertIsNotNone(mon.active_position)
            self.assertEqual(mon.active_position["direction"], "LONG")
            self.assertEqual(mon.active_position["lots"], 2)
            self.assertEqual(mon.active_position["entry_filled_lots"], 2)
            self.assertAlmostEqual(mon.active_position["real_entry_price"], 22100.0)
            self.assertTrue(mon.active_position["reconciled"])

            # 券商已無倉位 -> 清理本地殘留 active_position 與 pending_close
            mon.active_position["pending_close"] = {"req_lots": 2, "stage_type": "FINAL"}
            mon.api.list_positions.return_value = []
            mon._reconcile_broker_positions()
            self.assertIsNone(mon.active_position)


class TestParityPnLTaxAndBalanceIsolation(unittest.TestCase):
    """(f) 限價 10 根過期、TP1_RR=2.0 / MIN_SL_POINTS=20.0、期交稅與隔離餘額保護。"""

    def test_limit_order_10_bar_expiration_and_tp1_min_sl_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, mode="mock", entry_mode="limit")
            self.assertEqual(mon.tp1_rr, getattr(_cfg, "TP1_RR", 2.0))
            self.assertEqual(mon.default_rr, getattr(_cfg, "DEFAULT_RR", 3.0))
            self.assertEqual(mon.min_sl_points, getattr(_cfg, "MIN_SL_POINTS", 20.0))
            self.assertEqual(mon.max_pending_bars, 20)

            # 建立足夠讓 SMCDetector 運行的基底資料，再驗證限價於第 20 根保留、第 21 根逾時撤單
            mon._place_simulated_2stage_order(
                "LONG", entry_price=19900.0, sl_price=19880.0, tp1_price=19940.0, tp2_price=19960.0, signal_level=2, lots=2
            )
            self.assertIsNotNone(mon.pending_entry_order)

            base_ts = datetime.datetime(2026, 9, 18, 9, 5, 0)
            mon.history_1m = [
                {
                    "ts": base_ts + datetime.timedelta(minutes=i),
                    "open": 20000.0,
                    "high": 20005.0,
                    "low": 19995.0,
                    "close": 20002.0,
                    "volume": 100,
                }
                for i in range(60)
            ]
            for _ in range(mon.max_pending_bars):
                mon._analyze_and_print_state(trigger_actions=True)
            self.assertIsNotNone(mon.pending_entry_order)

            mon._analyze_and_print_state(trigger_actions=True)
            self.assertIsNone(mon.pending_entry_order)

            # 驗證限價參數對齊 TP1=2.0R、TP2=3.0R 與 MIN_SL_POINTS=20.0
            fake_bar = pd.Series({
                "ts": datetime.datetime(2026, 9, 18, 9, 30, 0),
                "open": 20000.0,
                "high": 20010.0,
                "low": 19998.0,
                "close": 20008.0,
                "trend_5m": "BULLISH",
                "is_volatile": True,
                "cisd_bullish": False,
                "cisd_bearish": False,
                "mss_bullish": True,
                "mss_bearish": False,
                "sweep_low": False,
                "sweep_high": False,
                "bullish_ob_low": 19995.0,
                "bullish_ob_high": 20005.0,
                "bearish_ob_low": np.nan,
                "bearish_ob_high": np.nan,
                "bullish_fvg_low": np.nan,
                "bullish_fvg_high": np.nan,
                "bearish_fvg_low": np.nan,
                "bearish_fvg_high": np.nan,
                "confirmed_sl_1m": 19990.0,
                "leg_low_1m": 19985.0,
            })
            fake_df = pd.DataFrame([fake_bar])
            with patch.object(mon.detector, "process_5m_structure", return_value=fake_df), \
                 patch.object(mon.detector, "process_1m_signals", return_value=fake_df):
                mon._analyze_and_print_state(trigger_actions=True)

            self.assertIsNotNone(mon.pending_entry_order)
            # ob_high=20005, ob_low=19995 -> raw dist=10 -> clamped to MIN_SL_POINTS=20 -> sl=19985, tp1=20045, tp2=20065
            self.assertEqual(mon.pending_entry_order["entry_price"], 20005.0)
            self.assertEqual(mon.pending_entry_order["sl"], 19985.0)
            self.assertEqual(mon.pending_entry_order["tp1"], 20045.0)
            self.assertEqual(mon.pending_entry_order["tp2"], 20065.0)

    def test_plan_b_defaults_and_min_signal_level_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            bal_path = os.path.join(tmp, "balance_mock.json")
            cache_path = os.path.join(tmp, "rolling.csv")
            with patch.object(LiveMonitor, "_init_history", return_value=None):
                default_mon = LiveMonitor(balance_file=bal_path, rolling_cache_file=cache_path)

            # 1. 無額外旗標時全面對齊方案 B (CAND_9)
            self.assertTrue(default_mon.time_filter)
            self.assertEqual(default_mon.entry_mode, "limit")
            self.assertEqual(default_mon.sl_mode, "two_stage")
            self.assertEqual(default_mon.tp_mode, "single")
            self.assertFalse(default_mon.isq_mode)
            self.assertFalse(default_mon.add_on_mode)
            self.assertEqual(default_mon.min_signal_level, 2)
            self.assertEqual(default_mon.default_rr, 3.0)
            self.assertEqual(default_mon.tp1_rr, 2.0)
            self.assertEqual(default_mon.max_pending_bars, 20)
            self.assertEqual(default_mon.min_sl_points, 20.0)
            self.assertEqual(default_mon.max_sl_points, 110.0)

            with patch.object(LiveMonitor, "_init_history", return_value=None):
                with self.assertRaises(ValueError):
                    LiveMonitor(min_signal_level=0, balance_file=bal_path, rolling_cache_file=cache_path)

            # 2. 1★ Sweep 被 min_signal_level=2 過濾不開倉，但 2★ MSS 正常進場且單階顯示 TP (3.0R)
            default_mon.history_1m = [
                {
                    "ts": datetime.datetime(2026, 9, 18, 9, 30, 0),
                    "open": 20000.0,
                    "high": 20010.0,
                    "low": 19995.0,
                    "close": 20008.0,
                    "volume": 100,
                }
            ]
            sweep_bar = pd.Series({
                "ts": datetime.datetime(2026, 9, 18, 9, 30, 0),
                "open": 20000.0,
                "high": 20010.0,
                "low": 19995.0,
                "close": 20008.0,
                "trend_5m": "BULLISH",
                "is_volatile": True,
                "cisd_bullish": False,
                "cisd_bearish": False,
                "mss_bullish": False,
                "mss_bearish": False,
                "sweep_low": True,
                "sweep_high": False,
                "bullish_ob_low": 19995.0,
                "bullish_ob_high": 20005.0,
                "bearish_ob_low": np.nan,
                "bearish_ob_high": np.nan,
                "bullish_fvg_low": np.nan,
                "bullish_fvg_high": np.nan,
                "bearish_fvg_low": np.nan,
                "bearish_fvg_high": np.nan,
                "confirmed_sl_1m": 19990.0,
                "leg_low_1m": 19985.0,
            })
            df_sweep = pd.DataFrame([sweep_bar])
            with patch.object(default_mon.detector, "process_5m_structure", return_value=df_sweep), \
                 patch.object(default_mon.detector, "process_1m_signals", return_value=df_sweep), \
                 patch("smc_trader.monitor.send_telegram_notification") as tg_mock:
                default_mon._analyze_and_print_state(trigger_actions=True)
            self.assertIsNone(default_mon.pending_entry_order)
            self.assertIsNone(default_mon.active_position)
            tg_mock.assert_not_called()

            # 3. 確認 min_signal_level=2 不影響既有的 Stage 2 1★ 反向出場
            two_stage_mon = _make_shioaji_monitor(tmp, mode="mock", tp_mode="two_stage", min_signal_level=2)
            two_stage_mon.history_1m = list(default_mon.history_1m)
            two_stage_mon.active_position = {
                "direction": "LONG",
                "entry_price": 20000.0,
                "real_entry_price": 20000.0,
                "sl": 20000.0,
                "tp1": 20040.0,
                "stage": 2,
                "remaining_lots": 1,
                "lots": 2,
                "entry_filled_lots": 1,
                "entry_fill_value": 20000.0,
                "pnl_stage1": 1000.0,
            }
            rev_sweep_bar = sweep_bar.copy()
            rev_sweep_bar["sweep_low"] = False
            rev_sweep_bar["sweep_high"] = True
            df_rev = pd.DataFrame([rev_sweep_bar])
            with patch.object(two_stage_mon.detector, "process_5m_structure", return_value=df_rev), \
                 patch.object(two_stage_mon.detector, "process_1m_signals", return_value=df_rev):
                two_stage_mon._analyze_and_print_state(trigger_actions=True)
            self.assertIsNone(two_stage_mon.active_position)

            # 4. 2★ MSS 正常掛單並正確計算 3.0R 單一目標價，TG 顯示 TP 而非 TP1
            mss_bar = sweep_bar.copy()
            mss_bar["sweep_low"] = False
            mss_bar["mss_bullish"] = True
            df_mss = pd.DataFrame([mss_bar])
            with patch.object(default_mon.detector, "process_5m_structure", return_value=df_mss), \
                 patch.object(default_mon.detector, "process_1m_signals", return_value=df_mss), \
                 patch("smc_trader.monitor.send_telegram_notification") as tg_mock:
                default_mon._analyze_and_print_state(trigger_actions=True)
            self.assertIsNotNone(default_mon.pending_entry_order)
            self.assertEqual(default_mon.pending_entry_order["tp2"], 20065.0)
            sent_texts = [call.args[0] for call in tg_mock.call_args_list]
            self.assertTrue(any("TP：20065" in txt and "TP1" not in txt for txt in sent_texts))

    def test_pnl_includes_futures_tax_and_balance_file_never_zeroed_on_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp)
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="微台近月")

            # Shioaji 2 口 22000 -> 22100 (+100pt * 50 * 2 = 10,000)
            # 扣手續費 20*2*2=80，期交稅 round(22000*50*2*0.00002)=44 + round(22100*50*2*0.00002)=44 -> 88
            # 淨損益 = 10000 - 80 - 88 = 9832
            net_pts, net_pnl = mon._calc_pnl(22000.0, 22100.0, "LONG", 2)
            self.assertEqual(net_pts, 100.0)
            self.assertEqual(net_pnl, 9832.0)

            # 驗證隔離與毀損保護
            mon._update_balance(1500.0)
            self.assertEqual(mon._get_balance(), 1500.0)
            with open(mon.balance_file, "w", encoding="utf-8") as f:
                f.write("{corrupted json")
            mon._update_balance(-500.0)  # 必須中止寫入，保留毀損檔案內容而非歸零覆寫
            with open(mon.balance_file, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "{corrupted json")

            # 預設檔名區分 shioaji / mock，且絕對不等於 data/balance.json
            with patch.object(LiveMonitor, "_init_history", return_value=None), \
                 patch.object(LiveMonitor, "_init_balance_file", return_value=None):
                m_sj = LiveMonitor(mode="shioaji")
                m_mk = LiveMonitor(mode="mock")
            self.assertTrue(m_sj.balance_file.endswith("balance_shioaji.json"))
            self.assertTrue(m_mk.balance_file.endswith("balance_mock.json"))
            self.assertFalse(m_sj.balance_file.endswith("balance.json"))


class TestAsyncTelegramAndLoggerFormatter(unittest.TestCase):
    """(g) 非同步 Telegram 佇列不阻塞呼叫端，且 AnsiStripFormatter 不就地污染 LogRecord。"""

    def test_async_telegram_does_not_block_caller(self):
        release_event = threading.Event()

        def slow_urlopen(*args, **kwargs):
            release_event.wait(timeout=2.0)
            resp = MagicMock()
            resp.__enter__.return_value = resp
            resp.read.return_value = b'{"ok":true}'
            return resp

        with patch("smc_trader.telegram_sender.TELEGRAM_TOKEN", "dummy_token"), \
             patch("smc_trader.telegram_sender.urllib.request.urlopen", side_effect=slow_urlopen) as mock_open:
            t0 = time.monotonic()
            ok = send_telegram_notification("non-blocking test", chat_id="-100123")
            elapsed = time.monotonic() - t0
            self.assertTrue(ok)
            self.assertLess(elapsed, 0.2)

            release_event.set()
            flushed = flush_telegram_queue(timeout=3.0)
            self.assertTrue(flushed)
            mock_open.assert_called_once()

    def test_ansi_strip_formatter_preserves_original_record(self):
        fmt = AnsiStripFormatter("%(message)s")
        raw_msg = "\033[92mGREEN\033[0m"
        rec = logging.LogRecord("test", logging.INFO, "", 1, raw_msg, (), None)
        stripped = fmt.format(rec)
        self.assertEqual(stripped, "GREEN")
        self.assertEqual(rec.msg, raw_msg)


class TestStage1AccumulationTwoStageSLAndTickExit(unittest.TestCase):
    """(h) 驗證二度 TP1 損益累加、two_stage SL (sl2==sl1 或直穿 sl2) 全平對齊、以及盤中逐 Tick 即時出場。"""

    def test_tp1_then_addon_then_tp1_accumulates_pnl_stage1(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(
                tmp, mode="mock", entry_mode="market", sl_mode="single", tp_mode="two_stage", add_on_mode=True
            )
            mon._place_simulated_2stage_order("LONG", 20000.0, 19980.0, 20040.0, signal_level=1, lots=2)
            self.assertIsNotNone(mon.active_position)

            # 第一次 TP1 平 1 口
            mon._send_close_order(1, "TP1", "第一次 TP1")
            first_pnl = mon.active_position["pnl_stage1"]
            self.assertGreater(first_pnl, 0.0)
            self.assertEqual(mon.active_position["stage"], 2)
            self.assertEqual(mon.active_position["remaining_lots"], 1)

            # 3★ CISD 同向加碼 1 口 -> 重置回 stage 1, signal_level=3, lots=2
            mon._add_on_position(
                "LONG", "3★ CISD", 20050.0, 20030.0, 20090.0, "2026-09-18 09:35:00", new_signal_level=3
            )
            self.assertEqual(mon.active_position["stage"], 1)
            self.assertEqual(mon.active_position["signal_level"], 3)
            self.assertEqual(mon.active_position["lots"], 2)
            self.assertEqual(mon.active_position["pnl_stage1"], first_pnl)

            # 第二次 TP1 平 1 口 -> pnl_stage1 必須累加而非覆寫
            mon._send_close_order(1, "TP1", "第二次 TP1")
            self.assertGreater(mon.active_position["pnl_stage1"], first_pnl)

    def test_two_stage_sl_full_close_when_sl2_equals_sl1_or_pierced(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(
                tmp, mode="mock", entry_mode="market", sl_mode="two_stage", tp_mode="single"
            )
            # 1. sl2 == sl1 時觸及停損應一次全平 2 口，不留殘單
            mon._place_simulated_2stage_order(
                "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, sl2_price=19980.0, tp2_price=20060.0
            )
            bar_equal_sl = {
                "ts": datetime.datetime(2026, 9, 18, 9, 31, 0),
                "high": 20005.0,
                "low": 19980.0,
                "close": 19980.0,
                "mss_bearish": False,
                "cisd_bearish": False,
                "sweep_high": False,
            }
            mon._check_position_settlement(bar_equal_sl)
            self.assertIsNone(mon.active_position)

            # 2. sl2 < sl1 (19950 < 19980)：僅觸及 sl1 (19975) 時平半倉 1 口 (SL1)
            mon._place_simulated_2stage_order(
                "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, sl2_price=19950.0, tp2_price=20060.0
            )
            bar_sl1_only = {
                "ts": datetime.datetime(2026, 9, 18, 9, 32, 0),
                "high": 20002.0,
                "low": 19975.0,
                "close": 19976.0,
                "mss_bearish": False,
                "cisd_bearish": False,
                "sweep_high": False,
            }
            mon._check_position_settlement(bar_sl1_only)
            self.assertIsNotNone(mon.active_position)
            self.assertTrue(mon.active_position["sl1_hit"])
            self.assertEqual(mon.active_position["remaining_lots"], 1)

            # 3. sl2 < sl1 (19950 < 19980)：單根直接殺穿 sl2 (19945 <= 19950) 時一次全平 2 口
            mon.active_position = None
            mon._place_simulated_2stage_order(
                "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, sl2_price=19950.0, tp2_price=20060.0
            )
            bar_pierce_sl2 = {
                "ts": datetime.datetime(2026, 9, 18, 9, 33, 0),
                "high": 20002.0,
                "low": 19945.0,
                "close": 19946.0,
                "mss_bearish": False,
                "cisd_bearish": False,
                "sweep_high": False,
            }
            mon._check_position_settlement(bar_pierce_sl2)
            self.assertIsNone(mon.active_position)

    def test_tick_exit_immediate_and_shioaji_unfilled_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. tick_exit_enabled=True：盤中 Tick 觸及停損立即平倉，不需等換分收棒
            mon_on = _make_shioaji_monitor(
                tmp, mode="mock", entry_mode="market", sl_mode="single", tp_mode="single", tick_exit_enabled=True
            )
            mon_on._place_simulated_2stage_order(
                "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, tp2_price=20060.0
            )
            self.assertIsNotNone(mon_on.active_position)
            mon_on._process_new_tick(19979.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 10))
            self.assertIsNone(mon_on.active_position)

            # 2. tick_exit_enabled=False：盤中 Tick 觸及停損不平倉，維持至收棒才處理
            mon_off = _make_shioaji_monitor(
                tmp, mode="mock", entry_mode="market", sl_mode="single", tp_mode="single", tick_exit_enabled=False
            )
            mon_off._place_simulated_2stage_order(
                "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, tp2_price=20060.0
            )
            mon_off._process_new_tick(19979.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 10))
            self.assertIsNotNone(mon_off.active_position)

            # 3. Shioaji 模式下初倉尚未收到成交回報 (entry_filled_lots == 0) 時，逐 Tick 不誤撤在途進場單
            mon_sj = _make_shioaji_monitor(
                tmp, mode="shioaji", entry_mode="market", sl_mode="single", tp_mode="single", tick_exit_enabled=True
            )
            mon_sj.api = MagicMock()
            mon_sj.contract = SimpleNamespace(code="MXFR1", name="微台近月")
            mon_sj.active_position = {
                "direction": "LONG",
                "entry_price": 20000.0,
                "sl": 19980.0,
                "sl2": 19980.0,
                "tp1": 20040.0,
                "tp2": 20060.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 0,
                "entry_fill_value": 0.0,
            }
            mon_sj._process_new_tick(19975.0, 3, datetime.datetime(2026, 9, 18, 9, 30, 5))
            self.assertIsNotNone(mon_sj.active_position)
            mon_sj.api.cancel_order.assert_not_called()

    def test_partial_fill_sl1_and_tp1_no_residual_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: Shioaji 目標 2 口僅成交 1 口，觸及 SL1 應全數以 SL 平倉，無殘留部位
            mon_sl = _make_shioaji_monitor(tmp, mode="shioaji", entry_mode="market", sl_mode="two_stage", tp_mode="two_stage")
            mon_sl.api = MagicMock()
            mon_sl.contract = SimpleNamespace(code="MXFR1", name="小台近月")
            mon_sl.api.Order.return_value = MagicMock()
            mon_sl.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="c_sl"))
            mon_sl.active_position = {
                "direction": "LONG", "entry_price": 22000.0, "real_entry_price": 22000.0,
                "sl": 21980.0, "sl2": 21950.0, "sl1_hit": False, "tp1": 22040.0, "tp2": 22060.0,
                "stage": 1, "lots": 2, "target_lots": 2, "entry_filled_lots": 1, "entry_fill_value": 22000.0,
                "entry_trade": SimpleNamespace(order=SimpleNamespace(id="e_sl")),
            }
            mon_sl._evaluate_price_exits(high=22000.0, low=21979.0, ref_dt=datetime.datetime(2026, 9, 18, 9, 35, 0), is_tick=True)
            self.assertEqual(mon_sl.active_position["pending_close"]["req_lots"], 1)
            self.assertEqual(mon_sl.active_position["pending_close"]["stage_type"], "SL")
            mon_sl._on_order_callback(sj.OrderState.FuturesDeal, {"action": "Sell", "price": 21979.0, "quantity": 1})
            self.assertIsNone(mon_sl.active_position)

            # Case B: Shioaji 目標 2 口僅成交 1 口，觸及 TP1 應以 FINAL 全平，無殘留部位
            mon_tp = _make_shioaji_monitor(tmp, mode="shioaji", entry_mode="market", sl_mode="two_stage", tp_mode="two_stage")
            mon_tp.api = MagicMock()
            mon_tp.contract = SimpleNamespace(code="MXFR1", name="小台近月")
            mon_tp.api.Order.return_value = MagicMock()
            mon_tp.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="c_tp"))
            mon_tp.active_position = {
                "direction": "LONG", "entry_price": 22000.0, "real_entry_price": 22000.0,
                "sl": 21980.0, "sl2": 21950.0, "sl1_hit": False, "tp1": 22040.0, "tp2": 22060.0,
                "stage": 1, "lots": 2, "target_lots": 2, "entry_filled_lots": 1, "entry_fill_value": 22000.0,
                "entry_trade": SimpleNamespace(order=SimpleNamespace(id="e_tp")),
            }
            mon_tp._evaluate_price_exits(high=22041.0, low=22000.0, ref_dt=datetime.datetime(2026, 9, 18, 9, 36, 0), is_tick=True)
            self.assertEqual(mon_tp.active_position["pending_close"]["req_lots"], 1)
            self.assertEqual(mon_tp.active_position["pending_close"]["stage_type"], "FINAL")
            mon_tp._on_order_callback(sj.OrderState.FuturesDeal, {"action": "Sell", "price": 22041.0, "quantity": 1})
            self.assertIsNone(mon_tp.active_position)

            # Case C: 直接進入 _process_settlement_deal (SL1/TP1) 且實得口數歸零時也必須清空 active_position
            for st in ("SL1", "TP1"):
                mon_d = _make_shioaji_monitor(tmp, mode="shioaji", entry_mode="market", sl_mode="two_stage", tp_mode="two_stage")
                mon_d.active_position = {
                    "direction": "LONG", "entry_price": 22000.0, "real_entry_price": 22000.0,
                    "sl": 21980.0, "sl2": 21950.0, "tp1": 22040.0, "stage": 1,
                    "lots": 2, "entry_filled_lots": 1, "entry_fill_value": 22000.0,
                }
                mon_d._process_settlement_deal(22010.0, {"req_lots": 1, "stage_type": st, "reason": f"test_{st}"})
                self.assertIsNone(mon_d.active_position)

    def test_mock_limit_fill_on_new_bar_first_tick_not_settled_by_prev_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, mode="mock", entry_mode="limit", sl_mode="single", tp_mode="single", tick_exit_enabled=True)
            # 舊 K 棒曾有極低點 19950（低於新多單 SL=19980）
            mon.current_bar_1m = {
                "ts": datetime.datetime(2026, 9, 18, 9, 30, 0),
                "open": 20010.0, "high": 20020.0, "low": 19950.0, "close": 20015.0, "volume": 10,
            }
            mon._place_simulated_2stage_order("LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, tp2_price=20060.0)
            self.assertIsNotNone(mon.pending_entry_order)

            # 模擬 _analyze_and_print_state 若在換棒時檢查舊棒 low=19950：必須在新限價單成交前執行
            def fake_analyze():
                if mon.active_position is not None:
                    mon._check_position_settlement(mon.history_1m[-1])

            with patch.object(mon, "_analyze_and_print_state", side_effect=fake_analyze):
                # 換棒第一筆 Tick 以 19999.0 觸發限價多單成交（高於 SL=19980）
                mon._process_new_tick(19999.0, 5, datetime.datetime(2026, 9, 18, 9, 31, 0))

            self.assertIsNone(mon.pending_entry_order)
            self.assertIsNotNone(mon.active_position)
            self.assertEqual(mon.active_position["entry_price"], 20000.0)

    def test_limit_gap_fill_keeps_structural_sl_tp_and_gap_filter_uses_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(tmp, mode="mock", entry_mode="limit", sl_mode="two_stage", tp_mode="two_stage")
            mon._place_simulated_2stage_order(
                "LONG", 20000.0, 19970.0, 20060.0, signal_level=2, lots=2, sl2_price=19940.0, tp2_price=20090.0
            )
            # 模擬跳空以更優價 19950 成交：對齊 Backtester，結構 SL/SL2/TP1/TP2 維持原點位
            ok = mon._activate_pending_entry_on_deal(19950.0, 2, "ord_gap")
            self.assertTrue(ok)
            self.assertEqual(mon.active_position["entry_price"], 19950.0)
            self.assertEqual(mon.active_position["sl"], 19970.0)
            self.assertEqual(mon.active_position["sl2"], 19940.0)
            self.assertEqual(mon.active_position["tp1"], 20060.0)
            self.assertEqual(mon.active_position["tp2"], 20090.0)

            # 驗證跳空過濾讀取 config.MAX_GAP_FILTER_POINTS
            mon_mkt = _make_shioaji_monitor(tmp, mode="mock", entry_mode="market")
            with patch.object(_cfg, "MAX_GAP_FILTER_POINTS", 150.0):
                mon_mkt._place_simulated_2stage_order("LONG", 20000.0, 19970.0, 20060.0, current_price=20200.0)
                self.assertIsNone(mon_mkt.active_position)
                mon_mkt._place_simulated_2stage_order("LONG", 20000.0, 19970.0, 20060.0, current_price=20100.0)
                self.assertIsNotNone(mon_mkt.active_position)

    def test_bar_close_cancels_pending_addon_limit_order_in_shioaji(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_shioaji_monitor(
                tmp, mode="shioaji", entry_mode="limit", sl_mode="single", tp_mode="single", add_on_mode=True
            )
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="小台近月")
            mon.api.Order.return_value = MagicMock()
            addon_trade = SimpleNamespace(order=SimpleNamespace(id="addon_lmt_1"))
            close_trade = SimpleNamespace(order=SimpleNamespace(id="close_mkt_1"))
            mon.api.place_order.return_value = close_trade

            mon.active_position = {
                "direction": "LONG", "entry_price": 22000.0, "real_entry_price": 22000.0,
                "sl": 21980.0, "sl2": 21980.0, "tp1": 22040.0, "tp2": 22060.0,
                "stage": 1, "lots": 2, "target_lots": 2, "entry_filled_lots": 2, "entry_fill_value": 44000.0,
                "pending_addon": {"req_lots": 1, "filled_lots": 0, "base_lots": 2, "trade": addon_trade, "ordno": "addon_lmt_1"},
                "_pre_addon_snapshot": {"lots": 2, "stage": 1},
            }

            # 收棒平倉 (is_tick=False) 觸及停損時，必須先撤銷在途加碼限價單並送出平倉單
            mon._evaluate_price_exits(high=22000.0, low=21975.0, ref_dt=datetime.datetime(2026, 9, 18, 9, 40, 0), is_tick=False)
            mon.api.cancel_order.assert_called_once_with(addon_trade)
            self.assertNotIn("pending_addon", mon.active_position)
            self.assertIn("pending_close", mon.active_position)

            # 隨後加碼單的 Cancelled 回報抵達時，不得誤刪 active_position 或破壞 pending_close
            mon._on_order_callback(
                sj.OrderState.FuturesOrder,
                {
                    "order": {"id": "addon_lmt_1", "action": "Buy"},
                    "status": {"status": "Cancelled"},
                    "operation": {"op_type": "Cancel", "op_code": "00"},
                },
            )
            self.assertIsNotNone(mon.active_position)
            self.assertIn("pending_close", mon.active_position)
            self.assertNotIn("addon_lmt_1", mon.active_position.get("_cancelled_addon_ordnos", set()))


if __name__ == "__main__":
    unittest.main()
