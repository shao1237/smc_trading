import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

# 測試不同參數組合
configs = [
    {
        'name': '基準策略 (09:00-11:00, ATR 0.9x, Pending 10m)',
        'time_ranges': [(datetime.time(9, 0), datetime.time(11, 0))],
        'atr_mult': 0.90,
        'max_pending': 10
    },
    {
        'name': '方案 A (放寬日盤時間至 08:45-13:00)',
        'time_ranges': [(datetime.time(8, 45), datetime.time(13, 0))],
        'atr_mult': 0.90,
        'max_pending': 10
    },
    {
        'name': '方案 B (日盤 08:45-13:00 + 夜盤開盤 15:00-17:00)',
        'time_ranges': [(datetime.time(8, 45), datetime.time(13, 0)), (datetime.time(15, 0), datetime.time(17, 0))],
        'atr_mult': 0.90,
        'max_pending': 10
    },
    {
        'name': '方案 C (日盤 08:45-13:00 + ATR 0.8x + Pending 15m)',
        'time_ranges': [(datetime.time(8, 45), datetime.time(13, 0))],
        'atr_mult': 0.80,
        'max_pending': 15
    },
    {
        'name': '方案 D (全天日夜盤主要時段 08:45-13:00 & 15:00-23:00 + ATR 0.8x)',
        'time_ranges': [(datetime.time(8, 45), datetime.time(13, 0)), (datetime.time(15, 0), datetime.time(23, 0))],
        'atr_mult': 0.80,
        'max_pending': 15
    }
]

print("\n" + "=" * 95)
print("                   SMC 策略：交易頻率與風控平衡優化方案矩陣 (半年 11.8 萬根 K 線)                   ")
print("=" * 95)
print(f"{'方案名稱':<42} | {'交易數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'獲利因子 PF':<11} | {'淨損益 (NTD)':<15}")
print("-" * 95)

for cfg in configs:
    detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=cfg['atr_mult'])
    df_5m_p = detector.process_5m_structure(df_5m)
    df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)
    
    # 建立自訂的 Backtester 進行時段過濾測試
    bt = Backtester()
    bt.max_pending_bars = cfg['max_pending']
    
    # 重寫 run 中的時間判斷邏輯
    bt.balance = bt.initial_capital
    bt.equity_curve = []
    bt.trades = []
    bt.position = None
    bt.pending_order = None
    
    for i in range(len(df_1m_p)):
        bar = df_1m_p.iloc[i].to_dict()
        ts = bar['ts']
        close = bar['close']
        high = bar['high']
        low = bar['low']
        trend_5m = bar['trend_5m']
        
        # 1. 檢查持倉出場
        if bt.position is not None:
            bt._check_position_exit(bar, i)
            
        # 2. 檢查強平
        bar_time = ts.time()
        if bt.position is not None:
            if datetime.time(13, 30) <= bar_time <= datetime.time(13, 45):
                bt._force_close_position(bar, i, "ISQ")
                
        # 3. 檢查掛單
        if bt.pending_order is not None:
            bt._check_pending_order(bar, i)
            if bt.position is not None:
                continue
                
        # 4. 尋找新交易
        is_in_range = False
        for tr in cfg['time_ranges']:
            if tr[0] <= bar_time <= tr[1]:
                is_in_range = True
                break
        if not is_in_range:
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        if trend_5m == "BULLISH":
            is_signal = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_signal:
                entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                entry_price = np.nan
                ob_high = bar['bullish_ob_high']
                fvg_high = bar['bullish_fvg_high']
                ob_low = bar['bullish_ob_low']
                
                if not np.isnan(ob_high):
                    entry_price = ob_high
                elif not np.isnan(fvg_high):
                    entry_price = fvg_high
                
                sl_price = ob_low if not np.isnan(ob_low) else bar['confirmed_sl_1m']
                if np.isnan(sl_price):
                    sl_price = low - 15.0
                    
                sl_points = entry_price - sl_price
                if sl_points <= 5.0:
                    sl_price = entry_price - 20.0
                    sl_points = 20.0
                if sl_points > bt.max_sl_points:
                    sl_price = entry_price - bt.max_sl_points
                    sl_points = bt.max_sl_points
                
                if not np.isnan(entry_price) and close > entry_price:
                    tp_price = entry_price + sl_points * bt.default_rr
                    bt.pending_order = {
                        'direction': 'LONG',
                        'entry_type': entry_type,
                        'entry_price': entry_price,
                        'sl': sl_price,
                        'tp': tp_price,
                        'setup_time': ts,
                        'setup_idx': i,
                        'bars_pending': 0
                    }
        elif trend_5m == "BEARISH":
            is_signal = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_signal:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                entry_price = np.nan
                ob_low = bar['bearish_ob_low']
                fvg_low = bar['bearish_fvg_low']
                ob_high = bar['bearish_ob_high']
                
                if not np.isnan(ob_low):
                    entry_price = ob_low
                elif not np.isnan(fvg_low):
                    entry_price = fvg_low
                
                sl_price = ob_high if not np.isnan(ob_high) else bar['confirmed_sh_1m']
                if np.isnan(sl_price):
                    sl_price = high + 15.0
                    
                sl_points = sl_price - entry_price
                if sl_points <= 5.0:
                    sl_price = entry_price + 20.0
                    sl_points = 20.0
                if sl_points > bt.max_sl_points:
                    sl_price = entry_price + bt.max_sl_points
                    sl_points = bt.max_sl_points

                if not np.isnan(entry_price) and close < entry_price:
                    tp_price = entry_price - sl_points * bt.default_rr
                    bt.pending_order = {
                        'direction': 'SHORT',
                        'entry_type': entry_type,
                        'entry_price': entry_price,
                        'sl': sl_price,
                        'tp': tp_price,
                        'setup_time': ts,
                        'setup_idx': i,
                        'bars_pending': 0
                    }
                    
    trades = bt.trades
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
        
        print(f"{cfg['name']:<42} | {cnt:<6} | {win_rate:<8.2f} | {real_rr:<9.2f} | {pf:<11.2f} | {net_pnl:+,.0f} NTD")
    else:
        print(f"{cfg['name']:<42} | {0:<6} | {0.00:<8.2f} | {0.00:<9.2f} | {0.00:<11.2f} | 0 NTD")

print("=" * 95)
