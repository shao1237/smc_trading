import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, MAX_SL_POINTS
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
df_5m_p = detector.process_5m_structure(df_5m)
df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)

def run_combined(df_proc, t_start=datetime.time(9, 0), t_end=datetime.time(11, 0), tp1_rr=2.0):
    trades = []
    position = None
    balance = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    
    n = len(df_proc)
    
    for i in range(n - 1):
        bar = df_proc.iloc[i].to_dict()
        ts = bar['ts']
        close, high, low, trend_5m = bar['close'], bar['high'], bar['low'], bar['trend_5m']
        bar_time = ts.time()
        
        # 1. 檢查持倉與平倉 (兩階段停利)
        if position is not None:
            dir_m = 1 if position['direction'] == 'LONG' else -1
            
            # Stage 1: 尚未到達 TP1 (持有 100% 部位)
            if position['stage'] == 1:
                closed = False
                exit_p = 0.0
                
                if position['direction'] == 'LONG':
                    if low <= position['sl']:
                        exit_p, closed = position['sl'], True
                        if closed:
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = net_pts * point_value - (2.0 * commission)
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'SL_100%'})
                            position = None
                    elif high >= position['tp1']:
                        exit_p = position['tp1']
                        net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                        net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5  # 50% 部位
                        balance += net_pnl
                        trades.append({'pnl': net_pnl, 'exit_type': 'TP1_50%'})
                        
                        position['stage'] = 2
                        position['sl'] = position['entry_price'] # Break-even
                        
                else: # SHORT
                    if high >= position['sl']:
                        exit_p, closed = position['sl'], True
                        if closed:
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = net_pts * point_value - (2.0 * commission)
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'SL_100%'})
                            position = None
                    elif low <= position['tp1']:
                        exit_p = position['tp1']
                        net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                        net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5
                        balance += net_pnl
                        trades.append({'pnl': net_pnl, 'exit_type': 'TP1_50%'})
                        
                        position['stage'] = 2
                        position['sl'] = position['entry_price']
                        
            # Stage 2: 已平倉 50% 並保本 (等待反轉訊號)
            elif position['stage'] == 2:
                closed = False
                exit_p = 0.0
                exit_type = ""
                
                if position['direction'] == 'LONG':
                    if low <= position['sl']:
                        exit_p, exit_type, closed = position['sl'], "Breakeven_50%", True
                    elif bar['mss_bearish'] or bar['sweep_high']:
                        exit_p, exit_type, closed = close, "ReverseSignal_50%", True
                else: # SHORT
                    if high >= position['sl']:
                        exit_p, exit_type, closed = position['sl'], "Breakeven_50%", True
                    elif bar['mss_bullish'] or bar['sweep_low']:
                        exit_p, exit_type, closed = close, "ReverseSignal_50%", True
                        
                if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                    exit_p, exit_type, closed = close, "ISQ_50%", True
                    
                if closed:
                    net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                    net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5  # 剩餘 50%
                    balance += net_pnl
                    trades.append({'pnl': net_pnl, 'exit_type': exit_type})
                    position = None
                    
        # 2. 尋找新進場訊號 (市價進場 Market Execution)
        if position is not None:
            continue
            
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
                next_open = df_proc.iloc[i+1]['open']
                if next_open > sl_price:
                    sl_pts = next_open - sl_price
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open - 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open - max_sl_pts, max_sl_pts
                    
                    tp1_price = next_open + sl_pts * tp1_rr
                    
                    position = {
                        'direction': 'LONG', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp1': tp1_price, 'stage': 1, 'entry_time': df_proc.iloc[i+1]['ts']
                    }

        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                ob_high = bar['bearish_ob_high']
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                next_open = df_proc.iloc[i+1]['open']
                if next_open < sl_price:
                    sl_pts = sl_price - next_open
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open + 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open + max_sl_pts, max_sl_pts
                    
                    tp1_price = next_open - sl_pts * tp1_rr
                    
                    position = {
                        'direction': 'SHORT', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp1': tp1_price, 'stage': 1, 'entry_time': df_proc.iloc[i+1]['ts']
                    }

    cnt = len(trades)
    if cnt > 0:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = (len(wins) / cnt) * 100
        avg_gain = np.mean([t['pnl'] for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t['pnl'] for t in losses])) if losses else 0
        real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
        net_pnl = sum([t['pnl'] for t in trades])
    else:
        win_rate, real_rr, net_pnl = 0.0, 0.0, 0.0
        
    return cnt, win_rate, real_rr, net_pnl

cnt, win_rate, real_rr, net_pnl = run_combined(df_1m_p, datetime.time(9, 0), datetime.time(11, 0))

print("\n" + "=" * 90)
print("       【市價進場 + 二階段分批停利】近半年 (11.8萬根K線) 混合回測結果 (09:00-11:00)       ")
print("=" * 90)
print(f"總交易筆數          : {cnt} 筆")
print(f"成交勝率            : {win_rate:.2f}%")
print(f"實際平均盈虧比 (R:R) : {real_rr:.2f}")
print(f"累積總損益          : {net_pnl:+,.0f} NTD")
print("=" * 90)
