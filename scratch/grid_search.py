import sys
import os
import datetime
import itertools
from pathlib import Path
import pandas as pd
import numpy as np
import multiprocessing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

def prepare_data():
    cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    df_1m = pd.read_csv(cache_path)
    df_1m['ts'] = pd.to_datetime(df_1m['ts'])
    df_5m = resample_to_5m(df_1m)
    
    detector = SMCDetector()
    df_5m_p = detector.process_5m_structure(df_5m)
    df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)
    return df_1m_p

def worker(task):
    df, flags = task
    bt = Backtester(**flags)
    trades, df_res = bt.run(df)
    
    pnl = bt.balance - bt.initial_capital
    win_trades = [t for t in trades if t['pnl'] > 0]
    wr = len(win_trades) / len(trades) if trades else 0.0
    count = len(trades)
    
    gross_profit = sum(t['pnl'] for t in win_trades)
    gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    pf = gross_profit / gross_loss if gross_loss != 0 else float('inf')
    
    peak = bt.initial_capital
    mdd = 0.0
    for t in trades:
        if t['balance_after'] > peak:
            peak = t['balance_after']
        dd = (peak - t['balance_after']) / peak if peak > 0 else 0
        if dd > mdd:
            mdd = dd
            
    return pnl, wr, count, pf, mdd, flags

if __name__ == '__main__':
    df = prepare_data()
    print("數據加載完畢，開始產生網格...")
    
    conds = {
        'time_filter': [True, False],
        'entry_mode': ['limit', 'market'],
        'sl_mode': ['single', 'two_stage'],
        'tp_mode': ['single', 'two_stage'],
        'isq_mode': [True, False],
        'add_on_mode': [False, True]
    }
    
    keys = list(conds.keys())
    combinations = list(itertools.product(*(conds[k] for k in keys)))
    
    tasks = [(df, dict(zip(keys, c))) for c in combinations]
        
    print(f"總共 {len(tasks)} 種組合，開始多核心運算...")
    results = []
    with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
        for r in pool.imap_unordered(worker, tasks):
            results.append(r)
            print(f"完成: {len(results)}/{len(tasks)}", end="\r")
            
    print("\n運算完成！")
    
    rows = []
    for pnl, wr, count, pf, mdd, flags in results:
        rows.append({
            'PNL': pnl,
            'WinRate': f"{wr*100:.1f}%",
            'Trades': count,
            'PF': round(pf, 2),
            'MDD%': f"{mdd*100:.1f}%",
            'Time': '09-11' if flags['time_filter'] else 'All',
            'Entry': flags['entry_mode'],
            'SL': flags['sl_mode'],
            'TP': flags['tp_mode'],
            'ISQ': 'Yes' if flags['isq_mode'] else 'No',
            'AddOn': 'Yes' if flags['add_on_mode'] else 'No'
        })
        
    res_df = pd.DataFrame(rows)
    res_df = res_df.sort_values(by='PNL', ascending=False)
    
    print("\n================= 最佳 10 組參數 =================\n")
    print(res_df.head(10).to_string(index=False))
    
    print("\n================= 最差 10 組參數 =================\n")
    print(res_df.tail(10).to_string(index=False))
    
    res_df.to_csv('scratch/grid_search_results.csv', index=False)
    print("\n完整結果已存檔至 scratch/grid_search_results.csv")
