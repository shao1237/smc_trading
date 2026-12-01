import datetime
import inspect
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import smc_trader.stats_validator as sv_mod
from smc_trader.backtester import Backtester
from smc_trader.data_provider import normalize_1m_timestamps, resample_to_5m, resolve_shioaji_contract
from smc_trader.monitor import LiveMonitor
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator


def _make_detector_golden_input(days: int = 5) -> pd.DataFrame:
    """產生確定性 1M 模擬 K 線資料供 golden 比對與效能測試。"""
    rng = np.random.default_rng(777)
    trading_days = pd.bdate_range("2026-07-06", periods=days)
    ts_chunks = [
        pd.date_range(day + pd.Timedelta(hours=8, minutes=45), periods=300, freq="1min")
        for day in trading_days
    ]
    ts = pd.DatetimeIndex(np.concatenate([c.values for c in ts_chunks]))
    n = len(ts)

    steps = rng.normal(0.0, 12.0, size=n)
    closes = 20000.0 + np.cumsum(steps)
    opens = np.empty(n, dtype=float)
    opens[0] = 20000.0
    opens[1:] = closes[:-1]
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, 5.0, size=n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.0, 5.0, size=n))

    volumes = np.clip(300.0 + rng.normal(0.0, 40.0, size=n), 50.0, None)
    spike_mask = rng.random(n) < 0.08
    volumes[spike_mask] *= rng.uniform(5.0, 10.0, size=int(spike_mask.sum()))

    return pd.DataFrame({
        "ts": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": np.round(volumes).astype(int),
    })


def _run_detector_pipeline(df_1m: pd.DataFrame) -> pd.DataFrame:
    """使用預設 SMCDetector 執行 5M 結構與 1M 訊號完整管線。"""
    detector = SMCDetector()
    df_5m = resample_to_5m(df_1m)
    df_5m_proc = detector.process_5m_structure(df_5m)
    return detector.process_1m_signals(df_1m, df_5m_proc)

def test_smc_detection():
    print("開始驗證 SMC 檢測演算法...")
    
    # 建立一個測試用 1M K 線資料 (共 20 根)
    # 人工構造一個：BULLISH sweep -> MSS -> CISD 結構
    # 初始價格：100.0
    ts = pd.date_range("2026-07-04 09:00:00", periods=20, freq="1min")
    
    # 用於觸發 swing points 的波動
    # 1. 前期高點在第 3 根: High=105.0
    # 2. 前期低點在第 6 根: Low=95.0
    # 3. 第 9 根跌破 95.0 到 94.0，但收盤在 96.0 (Liquidity Sweep)
    # 4. 第 12 根實體收盤漲破 105.0 到 107.0 (MSS)
    # 5. 引發突破的第 12 根伴隨大成交量與 FVG 形成 (CISD)
    
    opens =   [100, 101, 102, 103, 101, 98,  97,  96,  96,  98,  100, 101, 104, 106, 108, 107, 106, 108, 110, 112]
    highs =   [102, 103, 105, 104, 102, 100, 99,  98,  98,  101, 102, 103, 106, 108, 109, 108, 107, 109, 111, 113]
    lows =    [99,  100, 101, 100, 97,  95,  96,  95,  94,  96,  98,  100, 101, 105, 107, 106, 105, 107, 109, 111]
    closes =  [101, 102, 103, 101, 98,  96,  97,  97,  96,  100, 101, 102, 105, 107, 108, 106, 106, 108, 111, 112]
    volumes = [500, 600, 800, 500, 400, 300, 400, 350, 2000, 800, 700, 900, 1500, 3000, 800, 600, 500, 600, 700, 800]
    
    df_1m = pd.DataFrame({
        'ts': ts,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes
    })

    # 人工構造對齊的 5M 大結構（設為 BULLISH，否則 1M 不會交易）
    df_5m_processed = pd.DataFrame({
        'ts': pd.date_range("2026-07-04 09:00:00", periods=4, freq="5min"),
        'trend_5m': ["BULLISH", "BULLISH", "BULLISH", "BULLISH"],
        'confirmed_swing_high': [105.0, 105.0, 105.0, 105.0],
        'confirmed_swing_low': [95.0, 95.0, 95.0, 95.0],
        'active_break_level': [105.0, 105.0, 105.0, 105.0]
    })

    detector = SMCDetector(swing_window_1m=2, volume_ma_period=5, volume_mult=1.2)
    
    # 進行 1M 特徵標註
    df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)

    # 驗證 Swing 檢測是否正常運作
    print("-> 驗證 Swing High & Low:")
    sh_indices = df_1m_processed[df_1m_processed['is_swing_high'] == True].index.tolist()
    sl_indices = df_1m_processed[df_1m_processed['is_swing_low'] == True].index.tolist()
    print(f"   識別的 Swing High 索引: {sh_indices}")
    print(f"   識別的 Swing Low 索引: {sl_indices}")
    
    # 驗證 FVG 是否成功檢測
    # 多頭 FVG: 第 i-2 根的 High < 第 i 根的 Low。
    # 比如第 13 根的 Low 是 105.0，而第 11 根的 High 是 102.0，這會產生 FVG。
    print("-> 驗證 FVG 檢測:")
    fvg_indices = df_1m_processed[df_1m_processed['bullish_fvg_low'].notna()].index.tolist()
    print(f"   檢測到 Bullish FVG 的索引: {fvg_indices}")

    # 驗證 Sweep Low 檢測
    print("-> 驗證 Sweep Low 檢測:")
    sweep_low_indices = df_1m_processed[df_1m_processed['sweep_low'] == True].index.tolist()
    print(f"   檢測到 Sweep Low 的索引: {sweep_low_indices}")

    # 驗證 MSS 檢測
    print("-> 驗證 MSS Bullish 檢測:")
    mss_indices = df_1m_processed[df_1m_processed['mss_bullish'] == True].index.tolist()
    print(f"   檢測到 MSS Bullish 的索引: {mss_indices}")

    # 驗證 CISD 檢測
    print("-> 驗證 CISD Bullish 檢測:")
    cisd_indices = df_1m_processed[df_1m_processed['cisd_bullish'] == True].index.tolist()
    print(f"   檢測到 CISD Bullish 的索引: {cisd_indices}")

    # 執行回測引擎測試
    print("-> 驗證回測狀態機與交易撮合:")
    backtester = Backtester(initial_capital=1000000.0, default_rr=2.0)
    trades, df_res = backtester.run(df_1m_processed)
    print(f"   測試成交交易筆數: {len(trades)}")
    for t in trades:
        print(f"   交易方向: {t['direction']}, 進場時間: {t['entry_time']}, 進場價: {t['entry_price']}, 出場時間: {t['exit_time']}, 出場價: {t['exit_price']}, 盈虧: {t['pnl']:.1f}")

    print("SMC 演算法單元測試完成！\n")

def test_time_filter_seconds_precision():
    print("-> 驗證時間濾網秒級精度 (09:00:00 - 11:00:00):")
    
    def create_signal_df(ts_str):
        # 建立 2 根 K 棒，第 1 根觸發 bullish entry (mss_bullish & trend_5m=BULLISH)
        df = pd.DataFrame({
            'ts': [pd.Timestamp(ts_str), pd.Timestamp(ts_str) + pd.Timedelta(minutes=1)],
            'open': [100.0, 100.0],
            'high': [102.0, 102.0],
            'low': [99.0, 99.0],
            'close': [101.0, 101.0],
            'volume': [1000, 1000],
            'mss_bullish': [True, False],
            'mss_bearish': [False, False],
            'cisd_bullish': [False, False],
            'cisd_bearish': [False, False],
            'sweep_low': [False, False],
            'sweep_high': [False, False],
            'trend_5m': ["BULLISH", "BULLISH"],
            'is_volatile': [True, True],
            'bullish_ob_low': [99.0, 99.0],
            'bullish_ob_high': [101.0, 101.0],
            'leg_low_1m': [99.0, 99.0],
            'confirmed_sl_1m': [98.0, 98.0],
        })
        return df

    bt = Backtester(time_filter=True, entry_mode='market')
    
    # 測試 1: 11:00:30 (超過 11:00:00，不應進場)
    df_over = create_signal_df("2026-07-04 11:00:30")
    trades_over, _ = bt.run(df_over)
    assert len(trades_over) == 0 and len(bt.pending_orders) == 0, "11:00:30 應被時間濾網過濾"
    print("   [PASS] 11:00:30 成功被時間濾網過濾 (未建立委託)")

    # 測試 2: 08:59:30 (早於 09:00:00，不應進場)
    df_early = create_signal_df("2026-07-04 08:59:30")
    trades_early, _ = bt.run(df_early)
    assert len(trades_early) == 0 and len(bt.pending_orders) == 0, "08:59:30 應被時間濾網過濾"
    print("   [PASS] 08:59:30 成功被時間濾網過濾 (未建立委託)")

    # 測試 3: 11:00:00 (剛好 11:00:00，允許進場)
    df_exact = create_signal_df("2026-07-04 11:00:00")
    bt.run(df_exact)
    # Market entry 下單後會在部位中
    assert len(bt.positions) > 0 or len(bt.trades) > 0, "11:00:00 應允許建立委託"
    print("   [PASS] 11:00:00 允許建立委託")

    # 測試 4: 09:30:00 (時段內，允許進場)
    df_valid = create_signal_df("2026-07-04 09:30:00")
    bt.run(df_valid)
    assert len(bt.positions) > 0 or len(bt.trades) > 0, "09:30:00 應允許建立委託"
    print("   [PASS] 09:30:00 允許建立委託")

    print("時間濾網精度測試完成！\n")


def test_cisd_bullish_and_bearish_triggers():
    print("-> 驗證 CISD 多空雙向皆可觸發 (非死碼):")
    detector = SMCDetector(swing_window_1m=2, volume_ma_period=5, volume_mult=1.2)
    ts = pd.date_range("2026-07-06 09:00:00", periods=32, freq="1min")
    # 構造行情：
    # 0..9: 先產生 Swing High(110 @ idx 2) 與 Swing Low(100 @ idx 5)
    # 10: Sweep High (high=112 > 110, close=109 <= 110)
    # 12: Bearish MSS (close=98 < 100)，前面 idx 11 為陽線 (107->109) 建立 Bearish OB [106, 109]
    # 14..16: 快速向上反抽 + 爆量 + Bullish FVG (high[14]=101 < low[16]=105) 且 close[16]=112 > 109 -> cisd_bullish!
    #         idx 15 為陰線 (105->104, low=103, high=106) 成為新的 Bullish OB [103, 106]
    # 18..20: 快速向下殺破 + 爆量 + Bearish FVG (low[18]=110 > high[20]=102) 且 close[20]=99 < 103 -> cisd_bearish!
    opens  = [105, 106, 108, 106, 103, 101, 102, 104, 105, 106, 108, 107, 106, 99,  100, 105, 106, 111, 111, 109, 101, 100, 100, 101, 102, 101, 100, 101, 102, 101, 100, 101]
    highs  = [107, 108, 110, 107, 104, 103, 105, 106, 107, 108, 112, 109, 107, 101, 101, 106, 113, 113, 112, 110, 102, 101, 102, 103, 103, 102, 102, 103, 103, 102, 102, 102]
    lows   = [104, 105, 106, 103, 101, 100, 101, 103, 104, 105, 107, 106, 97,  98,  99,  103, 105, 110, 110, 104, 98,  99,  99,  100, 100, 100, 99,  100, 100, 100, 99,  100]
    closes = [106, 107, 107, 104, 102, 101, 104, 105, 106, 107, 109, 109, 98,  100, 100, 104, 112, 112, 111, 105, 99,  100, 101, 102, 101, 101, 101, 102, 101, 101, 101, 101]
    vols   = [300]*16 + [5000] + [300]*3 + [5000] + [300]*11
    df_1m = pd.DataFrame({'ts': ts, 'open': opens, 'high': highs, 'low': lows, 'close': closes, 'volume': vols})
    df_5m = pd.DataFrame({
        'ts': pd.date_range("2026-07-06 08:55:00", periods=8, freq="5min"),
        'trend_5m': ["BULLISH"]*8,
        'confirmed_swing_high': [110.0]*8,
        'confirmed_swing_low': [100.0]*8,
        'active_break_level': [105.0]*8,
    })
    res = detector.process_1m_signals(df_1m, df_5m)
    bull_idx = res.index[res['cisd_bullish']].tolist()
    bear_idx = res.index[res['cisd_bearish']].tolist()
    assert len(bull_idx) > 0, f"應觸發至少 1 次 cisd_bullish，實際為 {bull_idx}"
    assert len(bear_idx) > 0, f"應觸發至少 1 次 cisd_bearish，實際為 {bear_idx}"
    assert np.isnan(res.loc[bull_idx[0], 'bearish_ob_low']), "cisd_bullish 觸發後對立 Bearish OB 應已緩解清空"
    assert not np.isnan(res.loc[bull_idx[0], 'bullish_ob_low']), "cisd_bullish 新建之 Bullish OB 當根不應自我緩解"
    print(f"   [PASS] cisd_bullish={bull_idx}, cisd_bearish={bear_idx}")


def test_5m_bos_direct_reversal_unlocks_opposing_bos():
    print("-> 驗證 5M BOS 直接反轉會解鎖對向 consumed_sh / consumed_sl:")
    detector = SMCDetector(swing_window_5m=2, pullback_buffer_pts=5.0, pullback_buffer_min=5.0, pullback_buffer_max=5.0, atr_5m_period=3)
    # 構造 5M：
    # idx 2: Swing Low #1 = 100 -> idx 5 收 90 (< 100-5) 觸發 BEARISH (consumed_sl=100)
    # idx 7: Swing High #1 = 120 -> idx 10 收 130 (> 120+5) 直接反轉 BEARISH->BULLISH (應重置 consumed_sl!)
    # idx 12: Swing Low #2 = 110 (高於舊 consumed_sl=100!) -> idx 15 收 100 (< 110-5) 必須能再次觸發 BEARISH
    closes = [110, 108, 101, 105, 106, 90, 115, 120, 114, 115, 130, 118, 110, 115, 116, 100, 102, 103]
    highs  = [c + 2 for c in closes]
    lows   = [c - 2 for c in closes]
    highs[7] = 122  # SH #1 = 122, idx 10 close=130 > 122+5=127 -> BULLISH
    lows[2] = 100   # SL #1 = 100, idx 5 close=90 < 100-5=95 -> BEARISH
    lows[12] = 110  # SL #2 = 110 (>100), idx 15 close=100 < 110-5=105 -> 必須再次 BEARISH
    df_5m = pd.DataFrame({
        'ts': pd.date_range("2026-07-06 08:45:00", periods=len(closes), freq="5min"),
        'open': closes, 'high': highs, 'low': lows, 'close': closes, 'volume': [100]*len(closes),
    })
    res_5m = detector.process_5m_structure(df_5m)
    assert res_5m.loc[5, 'trend_5m'] == "BEARISH", f"idx 5 應為 BEARISH，實際 {res_5m.loc[5, 'trend_5m']}"
    assert res_5m.loc[10, 'trend_5m'] == "BULLISH", f"idx 10 應直接反轉為 BULLISH，實際 {res_5m.loc[10, 'trend_5m']}"
    assert res_5m.loc[15, 'trend_5m'] == "BEARISH", f"idx 15 在更高 Swing Low (110 > 100) 跌破後應解鎖 BEARISH，實際 {res_5m.loc[15, 'trend_5m']}"
    print("   [PASS] 5M BOS 直接反轉成功解鎖對向 BOS")


def test_normalize_1m_timestamps_and_resample():
    print("-> 驗證 bar-END 正規化冪等性與消除 13:45/05:00 偽 5M K 棒:")
    day_ts = pd.date_range("2026-07-06 08:46:00", "2026-07-06 13:45:00", freq="1min")
    night_ts = pd.date_range("2026-07-06 15:01:00", "2026-07-07 05:00:00", freq="1min")
    all_ts = day_ts.append(night_ts)
    df_raw = pd.DataFrame({
        'ts': all_ts, 'open': 20000.0, 'high': 20010.0, 'low': 19990.0, 'close': 20005.0, 'volume': 100
    })
    df_norm1 = normalize_1m_timestamps(df_raw)
    df_norm2 = normalize_1m_timestamps(df_norm1)
    assert df_norm1['ts'].iloc[0] == pd.Timestamp("2026-07-06 08:45:00")
    assert df_norm1['ts'].dt.strftime("%H:%M").eq("13:45").sum() == 0
    assert df_norm1['ts'].dt.strftime("%H:%M").eq("05:00").sum() == 0
    assert df_norm1['ts'].equals(df_norm2['ts']), "normalize_1m_timestamps 必須具備冪等性"

    df_5m = resample_to_5m(df_raw)
    hm_set = set(df_5m['ts'].dt.strftime("%H:%M"))
    assert "13:45" not in hm_set and "05:00" not in hm_set, f"不應出現 13:45/05:00 偽 5M 棒: {hm_set}"
    assert len(df_5m) == (300 + 840) // 5
    print(f"   [PASS] 5M 棒數={len(df_5m)}，無 13:45/05:00 偽 5M K 棒")


def test_detect_swings_non_zero_slice_index():
    print("-> 驗證非 0 起頭切片傳入 detect_swings / process_1m_signals 不越界:")
    ts = pd.date_range("2026-07-06 09:00:00", periods=40, freq="1min")
    df = pd.DataFrame({
        'ts': ts,
        'open': np.linspace(100, 110, 40),
        'high': np.linspace(102, 112, 40) + np.sin(np.arange(40)) * 5,
        'low': np.linspace(98, 108, 40) - np.cos(np.arange(40)) * 5,
        'close': np.linspace(101, 111, 40),
        'volume': 500,
    })
    df_slice = df.iloc[10:30].copy()  # index 10..29
    detector = SMCDetector(swing_window_1m=3)
    sw = detector.detect_swings(df_slice, 3)
    assert len(sw) == len(df_slice), f"長度不應膨脹: {len(sw)} != {len(df_slice)}"
    assert sw['ts'].notna().all(), "不應出現 NaT 壞列"
    assert list(sw.index) == list(df_slice.index)

    df_5m = pd.DataFrame({
        'ts': pd.date_range("2026-07-06 09:00:00", periods=8, freq="5min"),
        'trend_5m': ["BULLISH"] * 8,
        'confirmed_swing_high': [120.0] * 8,
        'confirmed_swing_low': [90.0] * 8,
        'active_break_level': [105.0] * 8,
    })
    proc = detector.process_1m_signals(df_slice, df_5m)
    assert len(proc) == len(df_slice) and proc['ts'].notna().all()

    # 順帶驗證 resolve_shioaji_contract 絕不退回 TXF
    txf_only_api = SimpleNamespace(Contracts=SimpleNamespace(Futures={"TXF": {"TXFR1": SimpleNamespace(code="TXFR1")}}))
    assert resolve_shioaji_contract(txf_only_api, "MXFR1") is None, "MXFR1 找不到時絕不可退回 TXFR1"
    print("   [PASS] 切片不越界且 MXFR1 拒絕退回 TXF")


def _make_isolated_monitor(tmp_dir: str, **kwargs) -> LiveMonitor:
    """建立不連線、使用臨時隔離餘額檔與快取檔的 LiveMonitor 實例。"""
    bal_path = os.path.join(tmp_dir, f"balance_{kwargs.get('mode', 'mock')}.json")
    cache_path = os.path.join(tmp_dir, "rolling_cache.csv")
    with patch.object(LiveMonitor, "_init_history", return_value=None):
        mon = LiveMonitor(
            mode=kwargs.pop("mode", "mock"),
            api_key="test_key",
            secret_key="test_secret",
            balance_file=bal_path,
            rolling_cache_file=cache_path,
            **kwargs,
        )
    mon.history_1m = []
    return mon


def test_tick_level_sl_tp():
    print("-> 驗證 LiveMonitor Tick-level 停損/停利與保本出場觸發:")
    with tempfile.TemporaryDirectory() as tmp:
        # 情境 A：兩階段停利 + 單一停損，驗證未觸及保留 -> TP1 轉 stage 2 保本 -> 觸及保本全平
        mon_a = _make_isolated_monitor(
            tmp,
            mode="mock",
            entry_mode="market",
            sl_mode="single",
            tp_mode="two_stage",
            tick_exit_enabled=True,
        )
        mon_a._place_simulated_2stage_order(
            "LONG", 20000.0, 19980.0, 20040.0, signal_level=2, lots=2, tp2_price=20060.0
        )
        assert mon_a.active_position is not None
        assert mon_a.active_position["stage"] == 1
        assert mon_a.active_position["lots"] == 2

        mon_a._process_new_tick(20010.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 1))
        assert mon_a.active_position is not None
        assert mon_a.active_position["stage"] == 1
        assert mon_a.active_position["lots"] == 2
        assert mon_a.active_position["sl"] == 19980.0

        mon_a._process_new_tick(20041.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 2))
        assert mon_a.active_position is not None
        assert mon_a.active_position["stage"] == 2
        assert mon_a.active_position["remaining_lots"] == 1
        assert mon_a.active_position["sl"] == 20000.0

        mon_a._process_new_tick(19999.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 3))
        assert mon_a.active_position is None

        # 情境 B：單一停利 + 單一停損空單，盤中 Tick 觸及停損立即全平
        mon_b = _make_isolated_monitor(
            tmp,
            mode="mock",
            entry_mode="market",
            sl_mode="single",
            tp_mode="single",
            tick_exit_enabled=True,
        )
        mon_b._place_simulated_2stage_order(
            "SHORT", 20000.0, 20020.0, 19960.0, signal_level=2, lots=2, tp2_price=19940.0
        )
        assert mon_b.active_position is not None
        mon_b._process_new_tick(20021.0, 5, datetime.datetime(2026, 9, 18, 9, 30, 20))
        assert mon_b.active_position is None
    print("   [PASS] Tick-level TP1 分批保本與 SL 即時出場正確")


def test_wfa_backtester_integration():
    print("-> 驗證 StatsValidator.run_walk_forward() 直接整合 Backtester:")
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

    with patch.object(sv_mod, "Backtester", wraps=sv_mod.Backtester) as spy:
        wfa = sv.run_walk_forward(
            df,
            num_folds=3,
            backtester_kwargs={"entry_mode": "market", "time_filter": False, "isq_mode": False},
            tp1_candidates=[2.0],
            rr_candidates=[3.5, 4.8],
        )

    assert len(wfa["folds"]) > 0, "至少應產生 1 個有效的 WFA fold"
    expected_calls = len(wfa["folds"]) * (1 * 2 + 1)
    assert spy.call_count == expected_calls, f"預期呼叫 Backtester {expected_calls} 次，實際 {spy.call_count}"

    param_pairs = set()
    for call in spy.call_args_list:
        kw = call.kwargs
        assert kw["point_value"] == 50.0
        assert kw["slippage"] == 2.0
        assert kw["commission"] == 20.0
        param_pairs.add((kw["tp1_rr"], kw["default_rr"]))

    assert (2.0, 3.5) in param_pairs and (2.0, 4.8) in param_pairs
    assert "run_custom_engine" not in inspect.getsource(StatsValidator)
    print(f"   [PASS] WFA 整合 Backtester 成功 (folds={len(wfa['folds'])}, calls={spy.call_count})")


def test_detector_performance_and_correctness():
    print("-> 驗證 SMCDetector NumPy 陣列預配置後之數值一致性與效能:")
    golden_path = Path(__file__).parent / "tests_data" / "smc_1m_signals_golden.pkl"
    assert golden_path.exists(), f"找不到 golden fixture: {golden_path}"
    golden = pd.read_pickle(golden_path)

    df_1m = _make_detector_golden_input()
    t0 = time.perf_counter()
    res = _run_detector_pipeline(df_1m)
    elapsed = time.perf_counter() - t0

    pd.testing.assert_frame_equal(res, golden)
    assert res["sweep_low"].any() and res["sweep_high"].any(), "golden 資料應包含多空 Sweep 訊號"
    assert res["mss_bullish"].any() and res["mss_bearish"].any(), "golden 資料應包含多空 MSS 訊號"
    assert res["bullish_fvg_low"].notna().any() and res["bearish_fvg_low"].notna().any(), "golden 資料應包含多空 FVG"
    assert res["bullish_ob_low"].notna().any() and res["bearish_ob_low"].notna().any(), "golden 資料應包含多空 OB"
    assert elapsed < 5.0, f"1,500 根 1M 管線耗時 {elapsed:.3f}s 超過 5.0s 上限"
    print(f"   [PASS] Golden 完全一致，1,500 根耗時={elapsed:.4f}s")


if __name__ == "__main__":
    test_smc_detection()
    test_time_filter_seconds_precision()
    test_cisd_bullish_and_bearish_triggers()
    test_5m_bos_direct_reversal_unlocks_opposing_bos()
    test_normalize_1m_timestamps_and_resample()
    test_detect_swings_non_zero_slice_index()
    test_tick_level_sl_tp()
    test_wfa_backtester_integration()
    test_detector_performance_and_correctness()
