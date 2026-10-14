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
    print(f"載入資料: {cache_path}")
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
    trades, _ = bt.run(df)
    return flags, trades

def calculate_mdd(trades):
    peak = 0.0
    mdd = 0.0
    equity = 0.0
    for t in trades:
        equity += t['pnl']
        if equity > peak:
            peak = equity
        # Use a fixed initial capital base to avoid infinite MDD if peak drops below 0
        dd = (peak - equity) / (1000000.0 + peak) 
        if dd > mdd:
            mdd = dd
    return mdd

def run_mcpt(trades, n_permutations=10000):
    if len(trades) < 2: return 0.0
    actual_mdd = calculate_mdd(trades)
    better_count = 0
    pnl_array = np.array([t['pnl'] for t in trades])
    
    for _ in range(n_permutations):
        np.random.shuffle(pnl_array)
        
        peak = 0.0
        mdd = 0.0
        equity = 0.0
        for pnl in pnl_array:
            equity += pnl
            if equity > peak:
                peak = equity
            dd = (peak - equity) / (1000000.0 + peak)
            if dd > mdd:
                mdd = dd
                
        # If random permutation has a WORSE (larger) MDD than actual, actual is better.
        if mdd >= actual_mdd:
            better_count += 1
            
    # p-value: probability that random permutation gets a BETTER (smaller) MDD than actual
    return 1.0 - (better_count / n_permutations)

def run_block_bootstrap(trades, block_size=10, n_bootstraps=10000):
    n = len(trades)
    if n < block_size: return 0, 0
    
    pnls = np.array([t['pnl'] for t in trades])
    bootstrap_pnls = []
    
    num_blocks = n // block_size + 1
    for _ in range(n_bootstraps):
        # random start indices for blocks
        starts = np.random.randint(0, n - block_size + 1, size=num_blocks)
        sample = np.concatenate([pnls[s:s+block_size] for s in starts])[:n]
        bootstrap_pnls.append(np.sum(sample))
        
    return np.percentile(bootstrap_pnls, 2.5), np.percentile(bootstrap_pnls, 97.5)

if __name__ == '__main__':
    df = prepare_data()
    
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
    
    print(f"啟動 {len(tasks)} 組回測 (1.5年資料)...")
    results = []
    with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
        for r in pool.imap_unordered(worker, tasks):
            results.append(r)
            print(f"完成: {len(results)}/{len(tasks)}", end="\r")
    print("\n回測完畢，開始統計驗證...\n")
    
    # 1. Bonferroni: 計算實質獨立組合數
    # 將每組的 trade PNL 序列轉成 hashable tuple
    unique_trade_seqs = set()
    total_pnls = []
    for flags, trades in results:
        seq = tuple(round(t['pnl'], 2) for t in trades)
        unique_trade_seqs.add(seq)
        total_pnls.append((sum(t['pnl'] for t in trades), flags, trades))
        
    n_eff = len(unique_trade_seqs)
    bonferroni_p = 0.05 / n_eff
    print(f"【Bonferroni 校正】")
    print(f"名目策略數: 64")
    print(f"實質獨立策略數 (N_eff): {n_eff}")
    print(f"修正後顯著水準: {bonferroni_p:.4f}\n")
    
    # 挑出最佳策略 前 10 名
    total_pnls.sort(key=lambda x: x[0], reverse=True)
    
    print(f"\n================= 最佳 10 組參數之統計驗證 =================")
    for rank in range(min(10, len(total_pnls))):
        best_pnl, best_flags, best_trades = total_pnls[rank]
        print(f"\n【Top {rank+1} 策略表現 (1.5年)】")
        print(f"參數: {best_flags}")
        print(f"總獲利: {best_pnl:,.0f} NTD, 交易筆數: {len(best_trades)}")
        
        # 2. Block Bootstrap
        ci_lower, ci_upper = run_block_bootstrap(best_trades, block_size=10)
        print(f"  [Block Bootstrap N=10000, block=10]")
        print(f"  95% 獲利信賴區間: [{ci_lower:,.0f}, {ci_upper:,.0f}] NTD")
        if ci_lower > 0:
            print("  -> 通過檢定 (95% 信心水準下獲利大於 0)")
        else:
            print("  -> 未通過檢定 (區間跨過 0，獲利可能來自雜訊)")
            
        # 3. MCPT (Monte Carlo Permutation Test on MDD)
        mcpt_p = run_mcpt(best_trades)
        print(f"  [MCPT 蒙地卡羅重排檢定 on MDD]")
        print(f"  實際 MDD 顯著性 p-value: {mcpt_p:.4f}")
        if mcpt_p < bonferroni_p:
            print("  -> 通過檢定 (MDD 優異並非偶然，具備實質抗跌序列)")
        else:
            print("  -> 未通過檢定 (此 MDD 在隨機重排中很容易出現)")
            
    # 4. WFA (Walk-Forward Analysis)
    print(f"\n【WFA 滾動前向分析 (Walk-Forward Analysis)】")
    # 將 18 個月切為: IS(3個月) -> OS(1個月), 每次往前捲動 1 個月
    # 共可切出 14 摺
    min_date = df['ts'].min()
    wfa_os_pnls = []
    
    print("Fold | IS Window              | OS Window              | OS PNL")
    print("-" * 70)
    
    # Pre-parse trade dates for all combinations to speed up
    parsed_results = []
    for flags, trades in results:
        trade_dates = np.array([t['exit_time'] for t in trades])
        trade_pnls = np.array([t['pnl'] for t in trades])
        parsed_results.append((flags, trade_dates, trade_pnls))
        
    for i in range(14):
        is_start = min_date + pd.DateOffset(months=i)
        is_end = is_start + pd.DateOffset(months=3)
        os_start = is_end
        os_end = os_start + pd.DateOffset(months=1)
        
        best_is_pnl = -float('inf')
        best_idx = -1
        
        for idx, (flags, t_dates, t_pnls) in enumerate(parsed_results):
            mask_is = (t_dates >= is_start) & (t_dates < is_end)
            is_pnl = t_pnls[mask_is].sum()
            if is_pnl > best_is_pnl:
                best_is_pnl = is_pnl
                best_idx = idx
                
        # 測試在 OS
        best_flags, t_dates, t_pnls = parsed_results[best_idx]
        mask_os = (t_dates >= os_start) & (t_dates < os_end)
        os_pnl = t_pnls[mask_os].sum() if len(t_pnls[mask_os]) > 0 else 0
        wfa_os_pnls.append(os_pnl)
        
        print(f" {i+1:02d}  | {is_start.strftime('%Y-%m')} ~ {is_end.strftime('%Y-%m')} | {os_start.strftime('%Y-%m')} ~ {os_end.strftime('%Y-%m')} | {os_pnl:,.0f} | 參數: {best_flags}")
        
    wfa_total = sum(wfa_os_pnls)
    win_folds = sum(1 for p in wfa_os_pnls if p > 0)
    print("-" * 70)
    print(f"WFA 樣本外總獲利: {wfa_total:,.0f} NTD")
    print(f"WFA 摺數勝率: {win_folds}/14 ({(win_folds/14)*100:.1f}%)")
