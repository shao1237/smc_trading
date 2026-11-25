import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from smc_trader.config import INITIAL_CAPITAL, DEFAULT_RR, MAX_SL_POINTS, SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

def calc_mdd(trades, initial_capital):
    peak = initial_capital
    mdd = 0.0
    for t in trades:
        balance = t['balance_after']
        if balance > peak:
            peak = balance
        dd = (peak - balance) / peak if peak > 0 else 0
        if dd > mdd:
            mdd = dd
    return mdd

def main():
    print("Loading data...")
    provider = ShioajiDataProvider(api_key="mock", secret_key="mock")
    df_1m = provider.get_1m_data(start_date="2025-01-01", end_date="2026-07-02")
    df_5m = resample_to_5m(df_1m)

    atr_mults = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    
    configs = [
        {"name": "Base", "max_sl2": None, "indep": False},
        {"name": "Plan A", "max_sl2": 200.0, "indep": False},
        {"name": "Plan B", "max_sl2": 60.0, "indep": True},
        {"name": "Plan A+B", "max_sl2": 200.0, "indep": True},
    ]
    
    results = []

    for atr in atr_mults:
        print(f"\nProcessing ATR_MULT = {atr}...")
        detector = SMCDetector(
            swing_window_5m=SWING_WINDOW_5M,
            swing_window_1m=SWING_WINDOW_1M,
            volume_ma_period=VOLUME_MA_PERIOD,
            volume_mult=VOLUME_MULT,
            atr_mult=atr
        )
        df_5m_processed = detector.process_5m_structure(df_5m)
        df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)
        
        for cfg in configs:
            bt = Backtester(
                initial_capital=INITIAL_CAPITAL,
                default_rr=DEFAULT_RR,
                max_sl_points=MAX_SL_POINTS,
                max_sl2_points=cfg['max_sl2'],
                addon_independent_legs=cfg['indep'],
                entry_mode='market',
                sl_mode='two_stage',
                tp_mode='single',
                add_on_mode=True
            )
            trades, _ = bt.run(df_1m_processed)
            
            total_pnl = sum(t['pnl'] for t in trades)
            win_trades = [t for t in trades if t['pnl'] > 0]
            wr = len(win_trades) / len(trades) if trades else 0.0
            
            gross_profit = sum(t['pnl'] for t in win_trades)
            gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
            pf = gross_profit / gross_loss if gross_loss != 0 else float('inf')
            mdd = calc_mdd(trades, INITIAL_CAPITAL)
            
            # Top 10 trades
            sorted_trades = sorted(trades, key=lambda x: x['pnl'], reverse=True)
            top_10 = sorted_trades[:10]
            top_10_pnl = sum(t['pnl'] for t in top_10)
            top_10_ratio = (top_10_pnl / gross_profit) if gross_profit > 0 else 0.0
            
            results.append({
                'ATR': atr,
                'Plan': cfg['name'],
                'PnL': total_pnl,
                'Trades': len(trades),
                'WR': wr,
                'PF': pf,
                'MDD': mdd,
                'Top10_PnL': top_10_pnl,
                'Top10_Ratio': top_10_ratio
            })

    # Print markdown table
    print("\n| ATR | Plan | PnL | Trades | WR | PF | MDD | Top 10 PnL | Top 10 Ratio (of Gross Profit) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['ATR']} | {r['Plan']} | {r['PnL']:,.0f} | {r['Trades']} | {r['WR']:.1%} | {r['PF']:.2f} | {r['MDD']:.1%} | {r['Top10_PnL']:,.0f} | {r['Top10_Ratio']:.1%} |")

if __name__ == '__main__':
    main()
