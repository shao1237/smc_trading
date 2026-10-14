import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, MAX_SL_POINTS, DEFAULT_RR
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

# 測試兩種交易發動組合：組合 #9 (08:45-13:00) 與 組合 #11 (全天無限制)
time_combos = [
    {"name": "組合 #9 (日盤 08:45-13:00)", "t_start": datetime.time(8, 45), "t_end": datetime.time(13, 0)},
    {"name": "組合 #11 (全天無限制)", "t_start": datetime.time(0, 0), "t_end": datetime.time(23, 59)}
]

def run_two_stage_sl_backtest(df_proc, t_start, t_end, is_two_stage=True, sl1_ratio=0.5):
    """
    sl1_ratio: SL1 的距離比例，預設 0.5 (即原本 SL 距離的一半先停損 50%)
    進場採用原本的「限價單回踩」模式。
    """
    trades = []
    position = None
    pending_order = None
    
    balance = 1000000.0
    initial_capital = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    max_pending_bars = 10
    
    n = len(df_proc)
    equity_curve = [initial_capital]
    
    for i in range(n - 1):
        bar = df_proc.iloc[i].to_dict()
        ts = bar['ts']
        close, high, low, trend_5m = bar['close'], bar['high'], bar['low'], bar['trend_5m']
        bar_time = ts.time()
        
        # 1. 檢查持倉與平倉
        if position is not None:
            dir_m = 1 if position['direction'] == 'LONG' else -1
            
            # --- 模式 A: 傳統單階段一次性 100% 停損 ---
            if not is_two_stage:
                closed = False
                exit_p = 0.0
                exit_type = ""
                if position['direction'] == 'LONG':
                    if low <= position['sl']: exit_p, exit_type, closed = position['sl'], "SL", True
                    elif high >= position['tp']: exit_p, exit_type, closed = position['tp'], "TP", True
                else:
                    if high >= position['sl']: exit_p, exit_type, closed = position['sl'], "SL", True
                    elif low <= position['tp']: exit_p, exit_type, closed = position['tp'], "TP", True
                    
                if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                    exit_p, exit_type, closed = close, "ISQ", True
                    
                if closed:
                    net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                    net_pnl = net_pts * point_value - (2.0 * commission)
                    balance += net_pnl
                    equity_curve.append(balance)
                    trades.append({'pnl': net_pnl, 'exit_type': exit_type})
                    position = None
                    
            # --- 模式 B: 全新二階段分批停損 (2-Stage Partial SL) ---
            else:
                # Stage 1: 尚未到達 SL1 (持有 100% 部位)
                if position['stage'] == 1:
                    closed = False
                    exit_p = 0.0
                    
                    if position['direction'] == 'LONG':
                        # 若跳空直接跌破 SL2 (全損)
                        if low <= position['sl2']:
                            exit_p, closed = position['sl2'], True
                            if closed:
                                net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                                net_pnl = net_pts * point_value - (2.0 * commission)
                                balance += net_pnl
                                trades.append({'pnl': net_pnl, 'exit_type': 'SL2_100% (Gap)'})
                                position = None
                        # 觸及 SL1 (先停損 50%)
                        elif low <= position['sl1']:
                            exit_p = position['sl1']
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5  # 50% 虧損
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'SL1_50%'})
                            
                            position['stage'] = 2
                            
                        # 觸及 TP (100% 停利)
                        elif high >= position['tp']:
                            exit_p = position['tp']
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = net_pts * point_value - (2.0 * commission)
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'TP_100%'})
                            position = None
                            
                    else: # SHORT
                        if high >= position['sl2']:
                            exit_p, closed = position['sl2'], True
                            if closed:
                                net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                                net_pnl = net_pts * point_value - (2.0 * commission)
                                balance += net_pnl
                                trades.append({'pnl': net_pnl, 'exit_type': 'SL2_100% (Gap)'})
                                position = None
                        elif high >= position['sl1']:
                            exit_p = position['sl1']
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'SL1_50%'})
                            
                            position['stage'] = 2
                            
                        elif low <= position['tp']:
                            exit_p = position['tp']
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = net_pts * point_value - (2.0 * commission)
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'TP_100%'})
                            position = None
                            
                    # 時間強平 (在 Stage 1 觸發時平 100%)
                    if position is not None and position['stage'] == 1:
                        if datetime.time(13, 30) <= bar_time <= datetime.time(13, 45):
                            exit_p = close
                            net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                            net_pnl = net_pts * point_value - (2.0 * commission)
                            balance += net_pnl
                            trades.append({'pnl': net_pnl, 'exit_type': 'ISQ_100%'})
                            position = None
                            
                # Stage 2: 已停損 50% (剩餘 50% 等待 SL2 或 TP)
                elif position['stage'] == 2:
                    closed = False
                    exit_p = 0.0
                    exit_type = ""
                    
                    if position['direction'] == 'LONG':
                        if low <= position['sl2']:
                            exit_p, exit_type, closed = position['sl2'], "SL2_50%", True
                        elif high >= position['tp']:
                            exit_p, exit_type, closed = position['tp'], "TP_50%", True
                    else: # SHORT
                        if high >= position['sl2']:
                            exit_p, exit_type, closed = position['sl2'], "SL2_50%", True
                        elif low <= position['tp']:
                            exit_p, exit_type, closed = position['tp'], "TP_50%", True
                            
                    if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                        exit_p, exit_type, closed = close, "ISQ_50%", True
                        
                    if closed:
                        net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * slippage)
                        net_pnl = (net_pts * point_value - (2.0 * commission)) * 0.5  # 剩餘 50%
                        balance += net_pnl
                        equity_curve.append(balance)
                        trades.append({'pnl': net_pnl, 'exit_type': exit_type})
                        position = None
                        
        # 2. 檢查掛單是否成交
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
                    'sl': pending_order['sl2'], # 單階段使用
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
                    
        # 3. 尋找新進場訊號 (限價單回踩)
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
                    
                    if sl2_price >= sl1_price:
                        sl2_price = sl1_price - 10.0
                        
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
                    
                    if sl2_price <= sl1_price:
                        sl2_price = sl1_price + 10.0
                        
                    tp_price = entry_price - sl_pts * DEFAULT_RR
                    
                    pending_order = {
                        'direction': 'SHORT', 'entry_price': entry_price,
                        'sl1': sl1_price, 'sl2': sl2_price, 'tp': tp_price, 'bars_pending': 0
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
print("             【二階段分批停損 vs 傳統單階段停損】近半年 (11.8萬根K線) 大數據對比矩陣             ")
print("=" * 105)
print(f"{'時段方案':<26} | {'停損機制':<24} | {'交易數':<6} | {'勝率%':<8} | {'盈虧比 R:R':<9} | {'PF':<7} | {'MDD%':<7} | {'淨損益 (NTD)':<14}")
print("-" * 105)

for combo in time_combos:
    res_single = run_two_stage_sl_backtest(df_1m_p, combo['t_start'], combo['t_end'], is_two_stage=False)
    res_two_stage = run_two_stage_sl_backtest(df_1m_p, combo['t_start'], combo['t_end'], is_two_stage=True, sl1_ratio=0.5)
    
    print(f"{combo['name']:<26} | {'單階段 100% 停損 (@全距)':<24} | {res_single['trades']:<6} | {res_single['win_rate']:<8.2f} | {res_single['real_rr']:<9.2f} | {res_single['pf']:<7.2f} | {res_single['mdd']:<7.2f} | {res_single['net_pnl']:+,.0f} NTD")
    print(f"{combo['name']:<26} | {'二階段分批停損 (SL1+SL2)':<24} | {res_two_stage['trades']:<6} | {res_two_stage['win_rate']:<8.2f} | {res_two_stage['real_rr']:<9.2f} | {res_two_stage['pf']:<7.2f} | {res_two_stage['mdd']:<7.2f} | {res_two_stage['net_pnl']:+,.0f} NTD")
    print("-" * 105)

print("=" * 105)
