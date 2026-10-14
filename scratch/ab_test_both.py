import sys
import os
import pandas as pd
from pathlib import Path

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

def run_test(df, max_sl2, independent_legs):
    bt = Backtester(
        time_filter=False,
        entry_mode='market',
        sl_mode='two_stage',
        tp_mode='single',
        isq_mode=False,
        add_on_mode=True,  # 必須開啟加碼，才能測試方案 B
        max_sl2_points=max_sl2,
        addon_independent_legs=independent_legs
    )
    trades, _ = bt.run(df)
    
    pnl = sum(t['pnl'] for t in trades)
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
            
    return pnl, wr, count, pf, mdd

if __name__ == '__main__':
    print("Loading data...")
    df = prepare_data()
    
    # [Baseline, Option A only, Option B only, Option A+B]
    test_cases = [
        ("基準 (皆關閉)", 60.0, False),
        ("方案 A (僅寬 SL2)", 200.0, False),
        ("方案 B (僅獨立腿)", 60.0, True),
        ("方案 A + B (雙開)", 200.0, True)
    ]
    
    print(f"{'Test Case':<18} | {'PNL':<10} | {'WinRate':<8} | {'Trades':<6} | {'PF':<5} | {'MDD%':<6}")
    print("-" * 75)
    
    for name, sl2, indep in test_cases:
        pnl, wr, count, pf, mdd = run_test(df, sl2, indep)
        print(f"{name:<18} | {pnl:<10.0f} | {wr*100:<7.1f}% | {count:<6} | {pf:<5.2f} | {mdd*100:<5.1f}%")
