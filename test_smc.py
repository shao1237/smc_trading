import pandas as pd
import numpy as np
from types import SimpleNamespace
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import normalize_1m_timestamps, resample_to_5m, resolve_shioaji_contract
from smc_trader.backtester import Backtester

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


if __name__ == "__main__":
    test_smc_detection()
    test_time_filter_seconds_precision()
    test_cisd_bullish_and_bearish_triggers()
    test_5m_bos_direct_reversal_unlocks_opposing_bos()
    test_normalize_1m_timestamps_and_resample()
    test_detect_swings_non_zero_slice_index()
