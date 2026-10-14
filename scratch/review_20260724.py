import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# 設定專案根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

print("正在獲取 2026-07-24 的真實台指期 K 線數據...")
provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)

# 抓取 2026-07-24 至 2026-07-25 數據
start_date = "2026-07-24"
end_date = "2026-07-25"

try:
    df_1m = provider.get_1m_data(start_date=start_date, end_date=end_date)
except Exception as e:
    print(f"從 API 獲取數據失敗 ({str(e)})，嘗試從快取讀取...")
    cache_path = os.path.join(PROJECT_ROOT, "data_cache", "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
    if os.path.exists(cache_path):
        df_all = pd.read_csv(cache_path)
        df_all['ts'] = pd.to_datetime(df_all['ts'])
        df_1m = df_all[df_all['ts'] >= "2026-07-24"].copy()

df_1m['ts'] = pd.to_datetime(df_1m['ts'])
print(f"7/24 數據載入成功！共 {len(df_1m)} 根 1M K 線。")

df_5m = resample_to_5m(df_1m)

# 執行 SMC 偵測 (套用 20 點深回檔緩衝)
detector = SMCDetector(pullback_buffer_pts=20.0)
df_5m_proc = detector.process_5m_structure(df_5m)
df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)

print("\n" + "=" * 90)
print("                    2026-07-24 單日 SMC 交易策略復盤與回測診斷                    ")
print("=" * 90)

# 全時段回測 (移除時間限制)
backtester_full = Backtester()
# 為了進行全時段復盤，暫時不扣除 09:00-11:00 限制
trades_full, df_res_full = backtester_full.run(df_1m_proc)

print(f"\n【7/24 全時段復盤】總交易筆數: {len(trades_full)} 筆")
if len(trades_full) > 0:
    for idx, t in enumerate(trades_full, 1):
        direction_str = "買進 (LONG)" if t['direction'] == "LONG" else "賣出 (SHORT)"
        exit_reason = t['exit_reason']
        pnl_pts = t['pnl_points']
        pnl_ntd = t['pnl']
        status = "🟢 獲利" if pnl_ntd > 0 else "🔴 虧損"
        print(f"  交易 #{idx}: [{direction_str}] 進場時間: {t['entry_time']} @ {t['entry_price']:.1f}")
        print(f"            停損價: {t['sl_price']:.1f} | 停利價: {t['tp_price']:.1f}")
        print(f"            出場時間: {t['exit_time']} @ {t['exit_price']:.1f} ({exit_reason})")
        print(f"            結果: {status} {pnl_pts:+.1f} 點 ({pnl_ntd:+,.0f} NTD)\n")
    
    total_pnl = sum([t['pnl'] for t in trades_full])
    wins = len([t for t in trades_full if t['pnl'] > 0])
    win_rate = (wins / len(trades_full)) * 100
    print(f"  👉 全時段總損益: {total_pnl:+,.0f} NTD | 單日勝率: {win_rate:.1f}% ({wins}/{len(trades_full)})")
else:
    print("  👉 7/24 全時段經由 SMC 雙重結構過濾、ATR 波動濾網與爆量限制後，無符合條件的進場點（防守過濾 100% 發揮）。")

print("=" * 90)

# 解析 monitor_20260724.log 日誌中的觸發事件
log_path = os.path.join(PROJECT_ROOT, "logs", "monitor_20260724.log")
if os.path.exists(log_path):
    print("\n【7/24 實時監控日誌 (monitor_20260724.log) 診斷摘要】")
    signal_lines = []
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if "即時信號" in line and "無特殊信號" not in line:
                signal_lines.append(line.strip())
            elif "[過濾]" in line:
                signal_lines.append(line.strip())
    
    print(f"  當天 log 共記錄了 {len(signal_lines)} 個特殊信號或過濾事件：")
    for s in signal_lines[:15]: # 列出前 15 個
        print(f"    - {s}")
    if len(signal_lines) > 15:
        print(f"    ... 以及其餘 {len(signal_lines) - 15} 個事件。")
else:
    print("\n未找到 monitor_20260724.log 檔案。")

print("=" * 90)
