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

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
df_5m_p = detector.process_5m_structure(df_5m)
df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)

# 模擬一階段「觸發即現價成交 (Market Execution)」機制
def run_market_execution_backtest(df_1m_proc, time_start=datetime.time(9, 0), time_end=datetime.time(11, 0)):
    trades = []
    position = None
    balance = 1000000.0
    slippage = 1.0  # 單邊 1 點
    commission = 50.0  # 單邊 50 元
    point_value = 50.0 # 每點 50 元
    
    n = len(df_1m_proc)
    
    for i in range(n - 1):
        bar = df_1m_proc.iloc[i].to_dict()
        ts = bar['ts']
        close = bar['close']
        high = bar['high']
        low = bar['low']
        trend_5m = bar['trend_5m']
        
        # 1. 檢查持倉平倉 (SL / TP)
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
                    
            # 檢查 13:30 時間強平
            bar_time = ts.time()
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
                    'net_points': net_pts,
                    'pnl': net_pnl,
                    'balance': balance
                })
                position = None
                
        # 2. 尋找新訊號並「立刻現價成交」
        if position is not None:
            continue
            
        bar_time = ts.time()
        if not (time_start <= bar_time <= time_end):
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        # 多頭訊號 (5M 為 BULLISH 時)
        if trend_5m == "BULLISH":
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                ob_low = bar['bullish_ob_low']
                ob_high = bar['bullish_ob_high']
                
                # 計算建議 SL 價位
                sl_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                
                # 開盤價直接現價成交 (下一根 K 線 Open)
                next_open = df_1m_proc.iloc[i+1]['open']
                
                # 檢查 OB 未失效 (現價 > SL 價位)
                if next_open > sl_price:
                    sl_pts = next_open - sl_price
                    if sl_pts <= 5.0:
                        sl_price = next_open - 20.0
                        sl_pts = 20.0
                    elif sl_pts > MAX_SL_POINTS:
                        sl_price = next_open - MAX_SL_POINTS
                        sl_pts = MAX_SL_POINTS
                    
                    tp_price = next_open + sl_pts * DEFAULT_RR
                    
                    position = {
                        'direction': 'LONG',
                        'entry_type': entry_type,
                        'entry_price': next_open,
                        'sl': sl_price,
                        'tp': tp_price,
                        'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }

        # 空頭訊號 (5M 為 BEARISH 時)
        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                ob_high = bar['bearish_ob_high']
                ob_low = bar['bearish_ob_low']
                
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                
                next_open = df_1m_proc.iloc[i+1]['open']
                
                # 檢查 OB 未失效 (現價 < SL 價位)
                if next_open < sl_price:
                    sl_pts = sl_price - next_open
                    if sl_pts <= 5.0:
                        sl_price = next_open + 20.0
                        sl_pts = 20.0
                    elif sl_pts > MAX_SL_POINTS:
                        sl_price = next_open + MAX_SL_POINTS
                        sl_pts = MAX_SL_POINTS
                    
                    tp_price = next_open - sl_pts * DEFAULT_RR
                    
                    position = {
                        'direction': 'SHORT',
                        'entry_type': entry_type,
                        'entry_price': next_open,
                        'sl': sl_price,
                        'tp': tp_price,
                        'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }
                    
    return trades

trades_mkt = run_market_execution_backtest(df_1m_p)

print("\n" + "=" * 90)
print("             【觸發即現價成交 (Market Execution)】近半年 (11.8萬根K線) 回測結果             ")
print("=" * 90)

cnt = len(trades_mkt)
if cnt > 0:
    wins = [t for t in trades_mkt if t['pnl'] > 0]
    losses = [t for t in trades_mkt if t['pnl'] <= 0]
    win_rate = (len(wins) / cnt) * 100
    
    avg_gain = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loss = abs(np.mean([t['pnl'] for t in losses])) if losses else 0
    real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
    
    tot_gain = sum([t['pnl'] for t in wins])
    tot_loss = abs(sum([t['pnl'] for t in losses]))
    pf = tot_gain / tot_loss if tot_loss > 0 else (99.9 if tot_gain > 0 else 0)
    net_pnl = sum([t['pnl'] for t in trades_mkt])
    
    print(f"總交易筆數          : {cnt} 筆 (獲利 {len(wins)} 筆 / 虧損 {len(losses)} 筆)")
    print(f"成交勝率            : {win_rate:.2f}%")
    print(f"實際平均盈虧比 (R:R) : {real_rr:.2f}")
    print(f"獲利因子 (PFactor)   : {pf:.2f}")
    print(f"累積總損益          : {net_pnl:+,.0f} NTD")
else:
    print("無成交筆數。")

print("=" * 90)
