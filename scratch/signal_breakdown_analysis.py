import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")

if os.path.exists(cache_path):
    df_1m = pd.read_csv(cache_path)
    df_1m['ts'] = pd.to_datetime(df_1m['ts'])
else:
    provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)
    df_1m = provider.get_1m_data(start_date="2026-01-01", end_date="2026-07-02")
    df_1m['ts'] = pd.to_datetime(df_1m['ts'])

print(f"數據載入成功！共 {len(df_1m)} 根 1M K 線。")

df_5m = resample_to_5m(df_1m)

# 套用深回檔緩衝 20 點
detector = SMCDetector(pullback_buffer_pts=20.0)
df_5m_proc = detector.process_5m_structure(df_5m)
df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)

backtester = Backtester()
trades, df_backtested = backtester.run(df_1m_proc)

print(f"全數據回測完成，共觸發 {len(trades)} 筆交易。")

df_trades = pd.DataFrame(trades)

def get_signal_star(entry_type):
    entry_type = str(entry_type).lower()
    if 'sweep' in entry_type:
        return "★ Sweep (流動性掠奪)"
    elif 'mss' in entry_type:
        return "★★ MSS (結構轉換)"
    elif 'cisd' in entry_type:
        return "★★★ CISD (交付改變)"
    return "未知訊號"

if len(df_trades) > 0:
    df_trades['star'] = df_trades['entry_type'].apply(get_signal_star)
    
    print("\n" + "=" * 90)
    print("                 【SMC 訊號階層 ★ vs ★★ vs ★★★ 勝率與績效切割分析】                 ")
    print("=" * 90)
    print(f"{'訊號類型':<25} | {'筆數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'獲利因子 PF':<11} | {'淨損益 (NTD)':<15}")
    print("-" * 90)
    
    for star in ["★ Sweep (流動性掠奪)", "★★ MSS (結構轉換)", "★★★ CISD (交付改變)"]:
        sub = df_trades[df_trades['star'] == star]
        cnt = len(sub)
        if cnt > 0:
            wins = sub[sub['pnl'] > 0]
            losses = sub[sub['pnl'] <= 0]
            win_rate = (len(wins) / cnt) * 100
            
            avg_gain = wins['pnl'].mean() if len(wins) > 0 else 0
            avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0
            real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
            
            tot_gain = wins['pnl'].sum()
            tot_loss = abs(losses['pnl'].sum())
            pf = tot_gain / tot_loss if tot_loss > 0 else (99.9 if tot_gain > 0 else 0)
            net_pnl = sub['pnl'].sum()
            
            print(f"{star:<25} | {cnt:<6} | {win_rate:<8.2f} | {real_rr:<9.2f} | {pf:<11.2f} | {net_pnl:+,.0f} NTD")
        else:
            print(f"{star:<25} | {0:<6} | {0.00:<8.2f} | {0.00:<9.2f} | {0.00:<11.2f} | 0 NTD")
            
    print("=" * 90)
    
    print("\n" + "=" * 90)
    print("                     【SMC 多單 (LONG) vs 空單 (SHORT) 勝率與績效分析】                     ")
    print("=" * 90)
    print(f"{'交易方向':<25} | {'筆數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'獲利因子 PF':<11} | {'淨損益 (NTD)':<15}")
    print("-" * 90)
    
    for d in ["LONG", "SHORT"]:
        d_name = "多單 (LONG)" if d == "LONG" else "空單 (SHORT)"
        sub = df_trades[df_trades['direction'] == d]
        cnt = len(sub)
        if cnt > 0:
            wins = sub[sub['pnl'] > 0]
            losses = sub[sub['pnl'] <= 0]
            win_rate = (len(wins) / cnt) * 100
            
            avg_gain = wins['pnl'].mean() if len(wins) > 0 else 0
            avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0
            real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
            
            tot_gain = wins['pnl'].sum()
            tot_loss = abs(losses['pnl'].sum())
            pf = tot_gain / tot_loss if tot_loss > 0 else (99.9 if tot_gain > 0 else 0)
            net_pnl = sub['pnl'].sum()
            
            print(f"{d_name:<25} | {cnt:<6} | {win_rate:<8.2f} | {real_rr:<9.2f} | {pf:<11.2f} | {net_pnl:+,.0f} NTD")
        else:
            print(f"{d_name:<25} | {0:<6} | {0.00:<8.2f} | {0.00:<9.2f} | {0.00:<11.2f} | 0 NTD")
            
    print("=" * 90)
    
    # 交叉維度分析: (多頭/空頭 x 訊號星級)
    print("\n" + "=" * 90)
    print("                 【交叉細分分析：多空方向 x 訊號星級 統計矩陣】                 ")
    print("=" * 90)
    print(f"{'細分組合':<30} | {'筆數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'淨損益 (NTD)':<15}")
    print("-" * 90)
    
    for d in ["LONG", "SHORT"]:
        for star in ["★ Sweep (流動性掠奪)", "★★ MSS (結構轉換)", "★★★ CISD (交付改變)"]:
            d_label = "多單" if d == "LONG" else "空單"
            star_label = star.split(" ")[0]
            label = f"{d_label} + {star}"
            
            sub = df_trades[(df_trades['direction'] == d) & (df_trades['star'] == star)]
            cnt = len(sub)
            if cnt > 0:
                wins = sub[sub['pnl'] > 0]
                losses = sub[sub['pnl'] <= 0]
                win_rate = (len(wins) / cnt) * 100
                avg_gain = wins['pnl'].mean() if len(wins) > 0 else 0
                avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0
                real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
                net_pnl = sub['pnl'].sum()
                print(f"{label:<30} | {cnt:<6} | {win_rate:<8.2f} | {real_rr:<9.2f} | {net_pnl:+,.0f} NTD")
            else:
                print(f"{label:<30} | {0:<6} | {0.00:<8.2f} | {0.00:<9.2f} | 0 NTD")
    print("=" * 90)
else:
    print("回測期間內無成交記錄。")
