import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# 設定專案根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

start_date = "2025-01-01"
end_date = "2026-07-02"

cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

def evaluate(mult, b_max, return_trades=False):
    detector = SMCDetector(pullback_buffer_atr_mult=mult, pullback_buffer_max=b_max)
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)
    
    backtester = Backtester()
    trades, _ = backtester.run(df_1m_proc)
    
    if return_trades:
        return trades
    
    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = (len(wins) / total_trades) * 100
        avg_gain = np.mean([t['pnl'] for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t['pnl'] for t in losses])) if losses else 0
        real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
        total_gain = sum([t['pnl'] for t in wins])
        total_loss = abs(sum([t['pnl'] for t in losses]))
        profit_factor = total_gain / total_loss if total_loss > 0 else 99.9
        net_profit = sum([t['pnl'] for t in trades])
    else:
        win_rate = real_rr = profit_factor = net_profit = 0.0
        
    return {
        'trades': total_trades,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'net_profit': net_profit
    }

print("="*80)
print(" 1. 二維聯合網格掃描 (Joint Grid Scan): mult x max")
print("="*80)
mults = [0.6, 1.0, 1.4, 1.8, 2.2]
maxes = [30.0, 40.0, 50.0, 60.0]

print(f"{'mult \ max':<12} | " + " | ".join([f"{m:>10.1f}" for m in maxes]))
print("-" * 65)

for mult in mults:
    row_strs = []
    for b_max in maxes:
        res = evaluate(mult, b_max)
        row_strs.append(f"{res['trades']}T/{res['net_profit']/1000:+.1f}k")
    print(f"{mult:<12.1f} | " + " | ".join([f"{s:>10}" for s in row_strs]))

print("\n" + "="*80)
print(" 2. 逐筆交易差異分析 (Trade-by-Trade Diff Analysis)")
print("="*80)

# 比較關鍵門檻，固定 max=40.0
trades_04 = evaluate(0.4, 40.0, return_trades=True)
trades_08 = evaluate(0.8, 40.0, return_trades=True)
trades_10 = evaluate(1.0, 40.0, return_trades=True)
trades_22 = evaluate(2.2, 40.0, return_trades=True)

def trade_sig(t):
    return f"{t['entry_time']} | {t['direction']}"

def compare_trade_sets(name_a, trades_a, name_b, trades_b):
    sig_a = {trade_sig(t): t for t in trades_a}
    sig_b = {trade_sig(t): t for t in trades_b}
    
    only_in_a = set(sig_a.keys()) - set(sig_b.keys())
    only_in_b = set(sig_b.keys()) - set(sig_a.keys())
    
    print(f"\n比較: {name_a} ({len(trades_a)} 筆) vs {name_b} ({len(trades_b)} 筆)")
    if not only_in_a and not only_in_b:
        print("  => 兩組交易完全相同！")
    else:
        if only_in_a:
            print(f"  [-] {name_a} 獨有 ({len(only_in_a)} 筆):")
            for sig in sorted(list(only_in_a)):
                print(f"      {sig} | 損益: {sig_a[sig]['pnl']:+} NTD")
        if only_in_b:
            print(f"  [+] {name_b} 獨有 ({len(only_in_b)} 筆):")
            for sig in sorted(list(only_in_b)):
                print(f"      {sig} | 損益: {sig_b[sig]['pnl']:+} NTD")

compare_trade_sets("mult=0.4 (虧損區)", trades_04, "mult=0.8 (轉盈區)", trades_08)
compare_trade_sets("mult=0.8 (轉盈區)", trades_08, "mult=1.0 (高原起點)", trades_10)
compare_trade_sets("mult=1.0 (高原起點)", trades_10, "mult=2.2 (邊緣極端)", trades_22)
