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

cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

# 測試「黃金訊號組合」: (多單僅限 MSS, 空單限 MSS + Sweep High, 剔除 CISD)
time_windows = [
    ("黃金時段 09:00 - 11:00", [(datetime.time(9, 0), datetime.time(11, 0))]),
    ("擴充時段 08:45 - 12:00", [(datetime.time(8, 45), datetime.time(12, 0))]),
    ("擴充時段 08:45 - 13:00", [(datetime.time(8, 45), datetime.time(13, 0))]),
    ("日盤+夜盤 08:45-13:00 & 15:00-18:00", [(datetime.time(8, 45), datetime.time(13, 0)), (datetime.time(15, 0), datetime.time(18, 0))])
]

print("\n" + "=" * 95)
print("             【黃金訊號組合】 (多單限 MSS + 空單限 MSS/Sweep) 交易頻率與績效矩陣             ")
print("=" * 95)
print(f"{'時段方案':<35} | {'交易數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'獲利因子 PF':<11} | {'淨損益 (NTD)':<15}")
print("-" * 95)

for name, tr_list in time_windows:
    detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
    df_5m_p = detector.process_5m_structure(df_5m)
    df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)
    
    bt = Backtester()
    bt.initial_capital = 1000000.0
    bt.balance = 1000000.0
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
        
        if bt.position is not None:
            bt._check_position_exit(bar, i)
            
        bar_time = ts.time()
        if bt.position is not None:
            if datetime.time(13, 30) <= bar_time <= datetime.time(13, 45):
                bt._force_close_position(bar, i, "ISQ")
                
        if bt.pending_order is not None:
            bt._check_pending_order(bar, i)
            if bt.position is not None:
                continue
                
        is_in_range = False
        for tr in tr_list:
            if tr[0] <= bar_time <= tr[1]:
                is_in_range = True
                break
        if not is_in_range:
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        # 多單僅限 MSS
        if trend_5m == "BULLISH" and bar['mss_bullish']:
            entry_type = "MSS Bullish"
            entry_price = ob_high if not np.isnan(ob_high := bar['bullish_ob_high']) else bar['bullish_fvg_high']
            sl_price = ob_low if not np.isnan(ob_low := bar['bullish_ob_low']) else bar['confirmed_sl_1m']
            if np.isnan(sl_price): sl_price = low - 15.0
            sl_pts = entry_price - sl_price
            if sl_pts <= 5.0: sl_price, sl_pts = entry_price - 20.0, 20.0
            if sl_pts > bt.max_sl_points: sl_price, sl_pts = entry_price - bt.max_sl_points, bt.max_sl_points
            
            if not np.isnan(entry_price) and close > entry_price:
                bt.pending_order = {
                    'direction': 'LONG', 'entry_type': entry_type, 'entry_price': entry_price,
                    'sl': sl_price, 'tp': entry_price + sl_pts * bt.default_rr,
                    'setup_time': ts, 'setup_idx': i, 'bars_pending': 0
                }
                
        # 空單限 MSS + Sweep High
        elif trend_5m == "BEARISH" and (bar['mss_bearish'] or bar['sweep_high']):
            entry_type = "Sweep High" if bar['sweep_high'] else "MSS Bearish"
            entry_price = ob_low if not np.isnan(ob_low := bar['bearish_ob_low']) else bar['bearish_fvg_low']
            sl_price = ob_high if not np.isnan(ob_high := bar['bearish_ob_high']) else bar['confirmed_sh_1m']
            if np.isnan(sl_price): sl_price = high + 15.0
            sl_pts = sl_price - entry_price
            if sl_pts <= 5.0: sl_price, sl_pts = entry_price + 20.0, 20.0
            if sl_pts > bt.max_sl_points: sl_price, sl_pts = entry_price + bt.max_sl_points, bt.max_sl_points
            
            if not np.isnan(entry_price) and close < entry_price:
                bt.pending_order = {
                    'direction': 'SHORT', 'entry_type': entry_type, 'entry_price': entry_price,
                    'sl': sl_price, 'tp': entry_price - sl_pts * bt.default_rr,
                    'setup_time': ts, 'setup_idx': i, 'bars_pending': 0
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
        print(f"{name:<35} | {cnt:<6} | {win_rate:<8.2f} | {real_rr:<9.2f} | {pf:<11.2f} | {net_pnl:+,.0f} NTD")
    else:
        print(f"{name:<35} | {0:<6} | {0.00:<8.2f} | {0.00:<9.2f} | {0.00:<11.2f} | 0 NTD")

print("=" * 95)
