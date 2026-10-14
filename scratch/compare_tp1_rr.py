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

# 測試 TP1 @ 2.0x RR vs TP1 @ 3.0x RR
def run_tp1_comparison(df_proc, t_start, t_end, tp1_rr=2.0):
    trades = []
    position = None
    balance = 1000000.0
    initial_capital = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    default_rr = 4.8
    
    n = len(df_proc)
    equity_curve = [initial_capital]
    
    for i in range(n - 1):
        bar = df_proc.iloc[i].to_dict()
        ts = bar['ts']
        close, high, low, trend_5m = bar['close'], bar['high'], bar['low'], bar['trend_5m']
        bar_time = ts.time()
        
        # 持倉處理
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
                        net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5
                        balance += net_pnl
                        trades.append({'pnl': net_pnl, 'exit_type': 'TP1_50%'})
                        
                        position['stage'] = 2
                        position['sl'] = position['entry_price']  # 保本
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
                        position['sl'] = position['entry_price']  # 保本
                        
            # Stage 2: 已平倉 50% 並保本 (持有剩餘 50% 部位)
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
                    net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5
                    balance += net_pnl
                    equity_curve.append(balance)
                    trades.append({'pnl': net_pnl, 'exit_type': exit_type})
                    position = None
                    
        if position is not None:
            continue
            
        if not (t_start <= bar_time <= t_end):
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        # 尋找新進場訊號
        if trend_5m == "BULLISH":
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                ob_low = bar['bullish_ob_low']
                sl_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                next_open = df_proc.iloc[i+1]['open']
                if next_open > sl_price:
                    sl_pts = next_open - sl_price
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open - 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open - max_sl_pts, max_sl_pts
                    
                    tp1_price = next_open + sl_pts * tp1_rr
                    position = {
                        'direction': 'LONG', 'entry_price': next_open,
                        'sl': sl_price, 'tp1': tp1_price, 'stage': 1
                    }

        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                ob_high = bar['bearish_ob_high']
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                next_open = df_proc.iloc[i+1]['open']
                if next_open < sl_price:
                    sl_pts = sl_price - next_open
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open + 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open + max_sl_pts, max_sl_pts
                    
                    tp1_price = next_open - sl_pts * tp1_rr
                    position = {
                        'direction': 'SHORT', 'entry_price': next_open,
                        'sl': sl_price, 'tp1': tp1_price, 'stage': 1
                    }

    cnt = len(trades)
    if cnt > 0:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = (len(wins) / cnt) * 100
        avg_gain = np.mean([t['pnl'] for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t['pnl'] for t in losses])) if losses else 0
        real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
        tot_gain = sum([t['pnl'] for t in wins])
        tot_loss = abs(sum([t['pnl'] for t in losses]))
        pf = tot_gain / tot_loss if tot_loss > 0 else (99.9 if tot_gain > 0 else 0)
        net_pnl = sum([t['pnl'] for t in trades])
        
        df_eq = pd.Series(equity_curve)
        mdd = ((df_eq.cummax() - df_eq) / df_eq.cummax() * 100).max()
    else:
        win_rate, real_rr, pf, mdd, net_pnl = 0.0, 0.0, 0.0, 0.0, 0.0
        
    return {
        'trades': cnt,
        'win_rate': win_rate,
        'real_rr': real_rr,
        'pf': pf,
        'mdd': mdd,
        'net_pnl': net_pnl
    }

print("\n" + "=" * 105)
print("           【第一口 TP1 參數優化對比】TP1 @ 2.0x R:R vs TP1 @ 3.0x R:R (半年 11.8 萬根 K 線)           ")
print("=" * 105)
print(f"{'時段方案':<26} | {'TP1 參數點位':<20} | {'交易數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'PF':<7} | {'MDD%':<7} | {'淨損益 (NTD)':<14}")
print("-" * 105)

combos = [
    {"name": "組合 #9 (日盤 08:45-13:00)", "t_start": datetime.time(8, 45), "t_end": datetime.time(13, 0)},
    {"name": "組合 #11 (全天無限制)", "t_start": datetime.time(0, 0), "t_end": datetime.time(23, 59)}
]

for combo in combos:
    res_2x = run_tp1_comparison(df_1m_p, combo['t_start'], combo['t_end'], tp1_rr=2.0)
    res_3x = run_tp1_comparison(df_1m_p, combo['t_start'], combo['t_end'], tp1_rr=3.0)
    
    print(f"{combo['name']:<26} | {'TP1 @ 2.0x R:R':<20} | {res_2x['trades']:<6} | {res_2x['win_rate']:<8.2f} | {res_2x['real_rr']:<9.2f} | {res_2x['pf']:<7.2f} | {res_2x['mdd']:<7.2f} | {res_2x['net_pnl']:+,.0f} NTD")
    print(f"{combo['name']:<26} | {'TP1 @ 3.0x R:R':<20} | {res_3x['trades']:<6} | {res_3x['win_rate']:<8.2f} | {res_3x['real_rr']:<9.2f} | {res_3x['pf']:<7.2f} | {res_3x['mdd']:<7.2f} | {res_3x['net_pnl']:+,.0f} NTD")
    print("-" * 105)

print("=" * 105)
