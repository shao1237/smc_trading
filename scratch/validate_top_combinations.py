import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, DEFAULT_RR, MAX_SL_POINTS
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator
import matplotlib.pyplot as plt

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
df_5m_p = detector.process_5m_structure(df_5m)
df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)

# 測試前三強組合
target_combos = [
    {"id": 7, "name": "組合 #7 (黃金極致防守: 09:00-11:00)", "time_start": datetime.time(9, 0), "time_end": datetime.time(11, 0)},
    {"id": 9, "name": "組合 #9 (日盤全能冠軍: 08:45-13:00)", "time_start": datetime.time(8, 45), "time_end": datetime.time(13, 0)},
    {"id": 11, "name": "組合 #11 (全天高頻獲利: 全天無限制)", "time_start": datetime.time(0, 0), "time_end": datetime.time(23, 59)}
]

def run_combo_backtest(df_1m_proc, t_start, t_end):
    trades = []
    position = None
    balance = 1000000.0
    initial_capital = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    default_rr = 4.8
    
    n = len(df_1m_proc)
    
    for i in range(n - 1):
        bar = df_1m_proc.iloc[i].to_dict()
        ts = bar['ts']
        close = bar['close']
        high = bar['high']
        low = bar['low']
        trend_5m = bar['trend_5m']
        bar_time = ts.time()
        
        if position is not None:
            dir_mult = 1 if position['direction'] == 'LONG' else -1
            closed = False
            exit_price = 0.0
            exit_type = ""
            
            if position['direction'] == 'LONG':
                if low <= position['sl']:
                    exit_price = position['sl']
                    exit_type = "SL"
                    closed = True
                elif high >= position['tp']:
                    exit_price = position['tp']
                    exit_type = "TP"
                    closed = True
            else:
                if high >= position['sl']:
                    exit_price = position['sl']
                    exit_type = "SL"
                    closed = True
                elif low <= position['tp']:
                    exit_price = position['tp']
                    exit_type = "TP"
                    closed = True
                    
            if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                exit_price = close
                exit_type = "ISQ"
                closed = True
                
            if closed:
                gross_pts = (exit_price - position['entry_price']) * dir_mult
                net_pts = gross_pts - (2.0 * slippage)
                net_pnl = net_pts * point_value - (2.0 * commission)
                balance += net_pnl
                
                trades.append({
                    'direction': position['direction'],
                    'entry_type': position['entry_type'],
                    'entry_time': position['entry_time'],
                    'entry_price': position['entry_price'],
                    'exit_time': ts,
                    'exit_price': exit_price,
                    'exit_type': exit_type,
                    'gross_points': gross_pts,
                    'net_points': net_pts,
                    'pnl': net_pnl,
                    'balance': balance
                })
                position = None
                
        if position is not None:
            continue
            
        # 檢查時間
        if not (t_start <= bar_time <= t_end):
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        if trend_5m == "BULLISH":
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                ob_low = bar['bullish_ob_low']
                sl_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                next_open = df_1m_proc.iloc[i+1]['open']
                if next_open > sl_price:
                    sl_pts = next_open - sl_price
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open - 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open - max_sl_pts, max_sl_pts
                    tp_price = next_open + sl_pts * default_rr
                    position = {
                        'direction': 'LONG', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp': tp_price, 'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }

        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                ob_high = bar['bearish_ob_high']
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                next_open = df_1m_proc.iloc[i+1]['open']
                if next_open < sl_price:
                    sl_pts = sl_price - next_open
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open + 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open + max_sl_pts, max_sl_pts
                    tp_price = next_open - sl_pts * default_rr
                    position = {
                        'direction': 'SHORT', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp': tp_price, 'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }

    return trades

print("\n" + "=" * 110)
print("             【前三強組合】 4 大高階學術統計檢定對比矩陣 (半年 11.8 萬根 K 線)             ")
print("=" * 110)
print(f"{'組合名稱':<35} | {'筆數':<5} | {'MCPT p-val':<10} | {'Bonferroni':<10} | {'WFE 效率%':<10} | {'Bootstrap 95% CI (NTD)':<25}")
print("-" * 110)

validator = StatsValidator()

for combo in target_combos:
    trades_c = run_combo_backtest(df_1m_p, combo['time_start'], combo['time_end'])
    cnt = len(trades_c)
    
    mcpt_res = validator.run_mcpt(trades_c, num_permutations=1000)
    boot_res = validator.run_bootstrap_ci(trades_c, num_bootstrap=1000)
    bonf_res = validator.run_bonferroni(mcpt_res['p_value'], num_tests=10)
    wfa_res = validator.run_walk_forward(df_1m, df_5m, num_folds=3, exec_type="B", t_start=combo['time_start'], t_end=combo['time_end'])
    
    ci_str = f"[{boot_res['low_ci']:+,.0f}, {boot_res['high_ci']:+,.0f}]"
    bonf_str = "PASS ✅" if bonf_res['passed'] else "FAIL ❌"
    
    print(f"{combo['name']:<35} | {cnt:<5} | {mcpt_res['p_value']:<10.4f} | {bonf_str:<10} | {wfa_res['wfe']:<10.2f}% | {ci_str:<25}")

print("=" * 110)
