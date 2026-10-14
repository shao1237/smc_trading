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

# 12 種組合定義
combinations = [
    {"id": 1, "exec": "A 二階段限價", "time_mode": "A 09:00-11:00", "trend_mode": "A 嚴格對齊", "expire": "10分鐘"},
    {"id": 2, "exec": "A 二階段限價", "time_mode": "A 09:00-11:00", "trend_mode": "B 放寬含NONE", "expire": "10分鐘"},
    {"id": 3, "exec": "A 二階段限價", "time_mode": "B 08:45-13:00", "trend_mode": "A 嚴格對齊", "expire": "10分鐘"},
    {"id": 4, "exec": "A 二階段限價", "time_mode": "B 08:45-13:00", "trend_mode": "B 放寬含NONE", "expire": "10分鐘"},
    {"id": 5, "exec": "A 二階段限價", "time_mode": "C 全天無限制", "trend_mode": "A 嚴格對齊", "expire": "10分鐘"},
    {"id": 6, "exec": "A 二階段限價", "time_mode": "C 全天無限制", "trend_mode": "B 放寬含NONE", "expire": "10分鐘"},
    {"id": 7, "exec": "B 一階段現價", "time_mode": "A 09:00-11:00", "trend_mode": "A 嚴格對齊", "expire": "免過期"},
    {"id": 8, "exec": "B 一階段現價", "time_mode": "A 09:00-11:00", "trend_mode": "B 放寬含NONE", "expire": "免過期"},
    {"id": 9, "exec": "B 一階段現價", "time_mode": "B 08:45-13:00", "trend_mode": "A 嚴格對齊", "expire": "免過期"},
    {"id": 10, "exec": "B 一階段現價", "time_mode": "B 08:45-13:00", "trend_mode": "B 放寬含NONE", "expire": "免過期"},
    {"id": 11, "exec": "B 一階段現價", "time_mode": "C 全天無限制", "trend_mode": "A 嚴格對齊", "expire": "免過期"},
    {"id": 12, "exec": "B 一階段現價", "time_mode": "C 全天無限制", "trend_mode": "B 放寬含NONE", "expire": "免過期"}
]

def run_single_combination(df_1m_proc, cfg):
    exec_type = cfg['exec']
    time_mode = cfg['time_mode']
    trend_mode = cfg['trend_mode']
    
    trades = []
    position = None
    pending_order = None
    balance = 1000000.0
    initial_capital = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    default_rr = 4.8
    max_pending = 10
    
    n = len(df_1m_proc)
    equity_curve = [initial_capital]
    
    for i in range(n - 1):
        bar = df_1m_proc.iloc[i].to_dict()
        ts = bar['ts']
        close = bar['close']
        high = bar['high']
        low = bar['low']
        trend_5m = bar['trend_5m']
        bar_time = ts.time()
        
        # 1. 持倉出場檢測 (SL / TP)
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
                equity_curve.append(balance)
                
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
                
        # 2. 二階段限價掛單檢測 (限 A 二階段模式)
        if exec_type.startswith("A") and pending_order is not None:
            po = pending_order
            triggered = False
            if po['direction'] == 'LONG':
                if low <= po['entry_price']: triggered = True
            else:
                if high >= po['entry_price']: triggered = True
                
            if triggered:
                position = {
                    'direction': po['direction'],
                    'entry_type': po['entry_type'],
                    'entry_price': po['entry_price'],
                    'sl': po['sl'],
                    'tp': po['tp'],
                    'entry_time': ts
                }
                pending_order = None
                continue
            else:
                po['bars_pending'] += 1
                if po['bars_pending'] >= max_pending:
                    pending_order = None
                    
        # 若已有持倉或待成交掛單，不再開新單
        if position is not None or pending_order is not None:
            continue
            
        # 3. 檢查時間限制
        is_time_ok = False
        if time_mode.startswith("A"):
            is_time_ok = (datetime.time(9, 0) <= bar_time <= datetime.time(11, 0))
        elif time_mode.startswith("B"):
            is_time_ok = (datetime.time(8, 45) <= bar_time <= datetime.time(13, 0))
        elif time_mode.startswith("C"):
            is_time_ok = True
            
        if not is_time_ok:
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        # 4. 檢查 5M 結構對齊
        is_bull_trend = (trend_5m == "BULLISH") if trend_mode.startswith("A") else (trend_5m in ["BULLISH", "NONE"])
        is_bear_trend = (trend_5m == "BEARISH") if trend_mode.startswith("A") else (trend_5m in ["BEARISH", "NONE"])
        
        # 多頭開倉
        if is_bull_trend:
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                ob_high = bar['bullish_ob_high']
                fvg_high = bar['bullish_fvg_high']
                ob_low = bar['bullish_ob_low']
                
                entry_price = ob_high if not np.isnan(ob_high) else fvg_high
                sl_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                
                if exec_type.startswith("A"):
                    # 限價委託邏輯
                    if not np.isnan(entry_price) and close > entry_price:
                        sl_pts = entry_price - sl_price
                        if sl_pts <= 5.0: sl_price, sl_pts = entry_price - 20.0, 20.0
                        if sl_pts > max_sl_pts: sl_price, sl_pts = entry_price - max_sl_pts, max_sl_pts
                        tp_price = entry_price + sl_pts * default_rr
                        pending_order = {
                            'direction': 'LONG', 'entry_type': entry_type, 'entry_price': entry_price,
                            'sl': sl_price, 'tp': tp_price, 'setup_time': ts, 'bars_pending': 0
                        }
                else:
                    # 現價/市價即時成交邏輯 (下根 K 線 Open)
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

        # 空頭開倉
        if position is None and pending_order is None and is_bear_trend:
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                ob_low = bar['bearish_ob_low']
                fvg_low = bar['bearish_fvg_low']
                ob_high = bar['bearish_ob_high']
                
                entry_price = ob_low if not np.isnan(ob_low) else fvg_low
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                
                if exec_type.startswith("A"):
                    if not np.isnan(entry_price) and close < entry_price:
                        sl_pts = sl_price - entry_price
                        if sl_pts <= 5.0: sl_price, sl_pts = entry_price + 20.0, 20.0
                        if sl_pts > max_sl_pts: sl_price, sl_pts = entry_price + max_sl_pts, max_sl_pts
                        tp_price = entry_price - sl_pts * default_rr
                        pending_order = {
                            'direction': 'SHORT', 'entry_type': entry_type, 'entry_price': entry_price,
                            'sl': sl_price, 'tp': tp_price, 'setup_time': ts, 'bars_pending': 0
                        }
                else:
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
        'id': cfg['id'],
        'exec': cfg['exec'],
        'time': cfg['time_mode'],
        'trend': cfg['trend_mode'],
        'expire': cfg['expire'],
        'trades': cnt,
        'win_rate': win_rate,
        'real_rr': real_rr,
        'pf': pf,
        'mdd': mdd,
        'net_pnl': net_pnl
    }

print("\n" + "=" * 115)
print("                   SMC 策略：12 組合全正交矩陣大數據交叉回測 (半年 11.8 萬根 K 線)                   ")
print("=" * 115)
print(f"{'#':<3} | {'觸發判定':<13} | {'建倉時間限制':<15} | {'5M結構對齊':<13} | {'筆數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'PF':<7} | {'MDD%':<7} | {'淨損益 (NTD)':<14}")
print("-" * 115)

matrix_results = []
for cfg in combinations:
    res = run_single_combination(df_1m_p, cfg)
    matrix_results.append(res)
    print(f"{res['id']:<3} | {res['exec']:<13} | {res['time']:<15} | {res['trend']:<13} | {res['trades']:<6} | {res['win_rate']:<8.2f} | {res['real_rr']:<9.2f} | {res['pf']:<7.2f} | {res['mdd']:<7.2f} | {res['net_pnl']:+,.0f} NTD")

print("=" * 115)
