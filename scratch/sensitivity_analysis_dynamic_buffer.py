import sys
import os
import datetime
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
from smc_trader.stats_validator import StatsValidator

# 設定大時間跨度 (2026-01-01 到 2026-07-02，共半年的大樣本歷史數據)
start_date = "2026-01-01"
end_date = "2026-07-02"

print(f"正在載入/下載大樣本歷史數據 ({start_date} 至 {end_date})...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")

if os.path.exists(cache_path):
    df_1m = pd.read_csv(cache_path)
    df_1m['ts'] = pd.to_datetime(df_1m['ts'])
else:
    provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)
    df_1m = provider.get_1m_data(start_date=start_date, end_date=end_date)
    df_1m['ts'] = pd.to_datetime(df_1m['ts'])

print(f"數據加載完成！共 {len(df_1m)} 根 1M K 線。")
df_5m = resample_to_5m(df_1m)

def evaluate_detector(detector_params):
    detector = SMCDetector(**detector_params)
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)
    
    backtester = Backtester()
    trades, df_backtested = backtester.run(df_1m_proc)
    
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
        profit_factor = total_gain / total_loss if total_loss > 0 else (99.9 if total_gain > 0 else 0)
        
        net_profit = sum([t['pnl'] for t in trades])
        
        df_eq = pd.DataFrame(backtester.equity_curve)
        df_eq['peak'] = df_eq['equity'].cummax()
        mdd = ((df_eq['peak'] - df_eq['equity']) / df_eq['peak'] * 100).max()
        
        try:
            validator = StatsValidator(trades=trades, equity_curve=df_eq, df_1m_processed=df_1m_proc)
            wfa_metrics = validator.run_walk_forward_analysis(folds=3)
            wfe = wfa_metrics.get('wfe', 0.0)
        except Exception:
            wfe = 0.0
    else:
        win_rate = 0.0
        real_rr = 0.0
        profit_factor = 0.0
        mdd = 0.0
        net_profit = 0.0
        wfe = 0.0
        
    return {
        'trades': total_trades,
        'win_rate': win_rate,
        'real_rr': real_rr,
        'profit_factor': profit_factor,
        'mdd': mdd,
        'wfe': wfe,
        'net_profit': net_profit
    }

# ==============================================================================
# 分析一：pullback_buffer_atr_mult (0.0x - 2.5x ATR) 倍數敏感度矩陣
# ==============================================================================
mult_candidates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]

print("\n" + "=" * 95)
print("  Part 1: pullback_buffer_atr_mult (0.0x - 2.5x ATR) 動態緩衝倍數敏感度矩陣分析  ")
print("=" * 95)
print(f"{'ATR Mult':<12} | {'Trades':<8} | {'WinRate%':<9} | {'Real R:R':<9} | {'PFactor':<9} | {'MDD%':<8} | {'WFE%':<8} | {'Net Profit':<13}")
print("-" * 95)

for mult in mult_candidates:
    res = evaluate_detector({'pullback_buffer_atr_mult': mult})
    print(f"{mult:<12.2f} | {res['trades']:<8} | {res['win_rate']:<9.2f} | {res['real_rr']:<9.2f} | {res['profit_factor']:<9.2f} | {res['mdd']:<8.2f} | {res['wfe']:<8.2f} | {res['net_profit']:+,.0f} NTD")

print("=" * 95)

# ==============================================================================
# 分析二：pullback_buffer_max (15 - 60 點) 上限門檻敏感度矩陣
# ==============================================================================
max_candidates = [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 80.0]

print("\n" + "=" * 95)
print("  Part 2: pullback_buffer_max (15 - 80 點) 動態緩衝上限門檻敏感度矩陣分析  ")
print("=" * 95)
print(f"{'Buffer Max':<12} | {'Trades':<8} | {'WinRate%':<9} | {'Real R:R':<9} | {'PFactor':<9} | {'MDD%':<8} | {'WFE%':<8} | {'Net Profit':<13}")
print("-" * 95)

for b_max in max_candidates:
    res = evaluate_detector({'pullback_buffer_max': b_max})
    print(f"{b_max:<12.1f} | {res['trades']:<8} | {res['win_rate']:<9.2f} | {res['real_rr']:<9.2f} | {res['profit_factor']:<9.2f} | {res['mdd']:<8.2f} | {res['wfe']:<8.2f} | {res['net_profit']:+,.0f} NTD")

print("=" * 95)
