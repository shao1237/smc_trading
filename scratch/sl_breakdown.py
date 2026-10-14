import sys
import os
import datetime
from pathlib import Path
import pandas as pd
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

# 我們可以直接 import 剛剛寫好的 run_two_stage_sl_backtest (稍微修改一下讓它回傳 trades)
from smc_trader.config import DATA_CACHE_DIR
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector

# 直接複製剛剛的函數，稍微修改讓它回傳 trades 列表
import numpy as np
from smc_trader.config import DEFAULT_RR

def get_trades_breakdown(df_proc, t_start, t_end, is_two_stage=True, sl1_ratio=0.5):
    trades = []
    position = None
    pending_order = None
    
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    max_pending_bars = 10
    
    n = len(df_proc)
    
    for i in range(n - 1):
        bar = df_proc.iloc[i].to_dict()
        ts = bar['ts']
        close, high, low, trend_5m = bar['close'], bar['high'], bar['low'], bar['trend_5m']
        bar_time = ts.time()
        
        if position is not None:
            dir_m = 1 if position['direction'] == 'LONG' else -1
            
            if position['stage'] == 1:
                closed = False
                exit_p = 0.0
                
                if position['direction'] == 'LONG':
                    if low <= position['sl2']:
                        exit_p, closed = position['sl2'], True
                        if closed:
                            trades.append({'exit_type': 'SL2_100% (Gap)'})
                            position = None
                    elif low <= position['sl1']:
                        exit_p = position['sl1']
                        trades.append({'exit_type': 'SL1_50%'})
                        position['stage'] = 2
                    elif high >= position['tp']:
                        exit_p = position['tp']
                        trades.append({'exit_type': 'TP_100%'})
                        position = None
                else: 
                    if high >= position['sl2']:
                        exit_p, closed = position['sl2'], True
                        if closed:
                            trades.append({'exit_type': 'SL2_100% (Gap)'})
                            position = None
                    elif high >= position['sl1']:
                        exit_p = position['sl1']
                        trades.append({'exit_type': 'SL1_50%'})
                        position['stage'] = 2
                    elif low <= position['tp']:
                        exit_p = position['tp']
                        trades.append({'exit_type': 'TP_100%'})
                        position = None
                        
                if position is not None and position['stage'] == 1:
                    if datetime.time(13, 30) <= bar_time <= datetime.time(13, 45):
                        trades.append({'exit_type': 'ISQ_100%'})
                        position = None
                        
            elif position['stage'] == 2:
                closed = False
                exit_type = ""
                
                if position['direction'] == 'LONG':
                    if low <= position['sl2']:
                        exit_type, closed = "SL2_50%", True
                    elif high >= position['tp']:
                        exit_type, closed = "TP_50%", True
                else: 
                    if high >= position['sl2']:
                        exit_type, closed = "SL2_50%", True
                    elif low <= position['tp']:
                        exit_type, closed = "TP_50%", True
                        
                if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                    exit_type, closed = "ISQ_50%", True
                    
                if closed:
                    trades.append({'exit_type': exit_type})
                    position = None
                    
        if pending_order is not None and position is None:
            triggered = False
            if pending_order['direction'] == 'LONG' and low <= pending_order['entry_price']:
                triggered = True
            elif pending_order['direction'] == 'SHORT' and high >= pending_order['entry_price']:
                triggered = True
                
            if triggered:
                position = {
                    'direction': pending_order['direction'],
                    'entry_price': pending_order['entry_price'],
                    'sl1': pending_order['sl1'],
                    'sl2': pending_order['sl2'],
                    'tp': pending_order['tp'],
                    'stage': 1
                }
                pending_order = None
            else:
                pending_order['bars_pending'] += 1
                if pending_order['bars_pending'] >= max_pending_bars:
                    pending_order = None
                    
        if position is not None or pending_order is not None:
            continue
            
        if not (t_start <= bar_time <= t_end):
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        if trend_5m == "BULLISH":
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                ob_high = bar['bullish_ob_high']
                fvg_high = bar['bullish_fvg_high']
                ob_low = bar['bullish_ob_low']
                
                entry_price = np.nan
                if not np.isnan(ob_high): entry_price = ob_high
                elif not np.isnan(fvg_high): entry_price = fvg_high
                
                sl1_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                sl2_price = bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else sl1_price - 15.0
                
                if not np.isnan(entry_price) and close > entry_price:
                    sl_pts = entry_price - sl1_price
                    if sl_pts <= 5.0: sl1_price, sl_pts = entry_price - 20.0, 20.0
                    if sl_pts > max_sl_pts: sl1_price, sl_pts = entry_price - max_sl_pts, max_sl_pts
                    if sl2_price >= sl1_price: sl2_price = sl1_price - 10.0
                        
                    tp_price = entry_price + sl_pts * DEFAULT_RR
                    
                    pending_order = {
                        'direction': 'LONG', 'entry_price': entry_price,
                        'sl1': sl1_price, 'sl2': sl2_price, 'tp': tp_price, 'bars_pending': 0
                    }

        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                ob_low = bar['bearish_ob_low']
                fvg_low = bar['bearish_fvg_low']
                ob_high = bar['bearish_ob_high']
                
                entry_price = np.nan
                if not np.isnan(ob_low): entry_price = ob_low
                elif not np.isnan(fvg_low): entry_price = fvg_low
                
                sl1_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                sl2_price = bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else sl1_price + 15.0
                
                if not np.isnan(entry_price) and close < entry_price:
                    sl_pts = sl1_price - entry_price
                    if sl_pts <= 5.0: sl1_price, sl_pts = entry_price + 20.0, 20.0
                    if sl_pts > max_sl_pts: sl1_price, sl_pts = entry_price + max_sl_pts, max_sl_pts
                    if sl2_price <= sl1_price: sl2_price = sl1_price + 10.0
                        
                    tp_price = entry_price - sl_pts * DEFAULT_RR
                    
                    pending_order = {
                        'direction': 'SHORT', 'entry_price': entry_price,
                        'sl1': sl1_price, 'sl2': sl2_price, 'tp': tp_price, 'bars_pending': 0
                    }

    return trades

print("正在加載半年歷史數據...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
df_5m_p = detector.process_5m_structure(df_5m)
df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)

# 全天無限制回測
trades = get_trades_breakdown(df_1m_p, datetime.time(0, 0), datetime.time(23, 59))
counts = Counter([t['exit_type'] for t in trades])

sl1_count = counts.get('SL1_50%', 0)
sl2_count = counts.get('SL2_50%', 0)
tp_after_sl1_count = counts.get('TP_50%', 0)
isq_after_sl1_count = counts.get('ISQ_50%', 0)

print("\n========== [跌破 OB 邊界後的流向分析] (全天無限制時段) ==========")
print(f"總共觸發跌破 OB (SL1) 的次數: {sl1_count} 次")
print("在這其中：")
print(f"1. 繼續惡化並跌破結構低點 (SL2) : {sl2_count} 次 ({sl2_count/sl1_count*100:.1f}%)")
print(f"2. 沒有跌破結構，成功反轉獲利 (TP): {tp_after_sl1_count} 次 ({tp_after_sl1_count/sl1_count*100:.1f}%)")
print(f"3. 撐到收盤仍未分出勝負 (ISQ)     : {isq_after_sl1_count} 次 ({isq_after_sl1_count/sl1_count*100:.1f}%)")
print("=================================================================")
