import sys
import os
import pandas as pd
import numpy as np
import datetime
sys.path.insert(0, os.path.abspath('..'))
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
# === 參數設定 ===
INITIAL_CAPITAL = 100000
POINT_VALUE = 50.0  # 小台指 1 點 = 50 NTD
COMMISSION = 25.0
SLIPPAGE = 1.0
MAX_SL_POINTS = 80.0
TP1_RR = 3.0
def run_latest_monitor_logic(df_proc, t_start, t_end):
    balance = INITIAL_CAPITAL
    equity_curve = [balance]
    trades = []
    
    position = None
    for i in range(len(df_proc)-1):
        bar = df_proc.iloc[i]
        next_open = df_proc.iloc[i+1]['open']
        high = bar['high']
        low = bar['low']
        close = bar['close']
        ts = bar['ts']
        bar_time = ts.time()
        
        trend_5m = bar.get('trend_5m', 'NONE')
        
        # === 1. 處理已有持倉 ===
        if position is not None:
            closed = False
            exit_p = 0.0
            exit_type = ""
            dir_m = 1 if position['direction'] == 'LONG' else -1
            
            # --- Stage 1: 未達 TP1，持有 100% ---
            if position['stage'] == 1:
                if position['direction'] == 'LONG':
                    if low <= position['sl']:
                        exit_p, closed = position['sl'], True
                        exit_type = 'SL_100%'
                    elif high >= position['tp1']:
                        exit_p = position['tp1']
                        net_pts = (exit_p - position['entry_price']) * dir_m - (2.0 * SLIPPAGE)
                        net_pnl = (net_pts * POINT_VALUE - (2.0 * COMMISSION)) * 0.5
                        balance += net_pnl
                        trades.append({'pnl': net_pnl, 'exit_type': 'TP1_50%'})
                        
                        position['stage'] = 2
                        position['sl'] = position['sl2'] if not np.isnan(position['sl2']) else position['entry_price']
                        position['realized_pnl_50'] = net_pnl
                else: # SHORT