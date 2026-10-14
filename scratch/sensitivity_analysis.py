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

# 設定大時間跨度 (例如 2026-01-01 到 2026-07-02，共半年的大樣本歷史數據)
start_date = "2026-01-01"
end_date = "2026-07-02"

print(f"正在載入/下載大樣本歷史數據 ({start_date} 至 {end_date})...")
provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)
df_1m = provider.get_1m_data(start_date=start_date, end_date=end_date)

df_1m['ts'] = pd.to_datetime(df_1m['ts'])
print(f"數據加載完成！共 {len(df_1m)} 根 1M K 線。")

df_5m = resample_to_5m(df_1m)

# 參數敏感度分析掃描 (深回檔緩衝點數 0 點到 30 點)
buffers = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
results = []

print("\n" + "=" * 90)
print("              SMC 新策略變體：深回檔緩衝點數 (0 - 30 點) 參數敏感度矩陣分析              ")
print("=" * 90)
print(f"{'Buffer (pt)':<12} | {'Trades':<8} | {'WinRate%':<9} | {'Real R:R':<9} | {'PFactor':<9} | {'MDD%':<8} | {'WFE%':<8} | {'Net Profit':<13}")
print("-" * 90)

for buf in buffers:
    detector = SMCDetector(pullback_buffer_pts=buf)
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
        
        # 進行 Walk-Forward 分析以獲取 WFE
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
        
    results.append({
        'buffer': buf,
        'trades': total_trades,
        'win_rate': win_rate,
        'real_rr': real_rr,
        'profit_factor': profit_factor,
        'mdd': mdd,
        'wfe': wfe,
        'net_profit': net_profit
    })
    
    print(f"{buf:<12.1f} | {total_trades:<8} | {win_rate:<9.2f} | {real_rr:<9.2f} | {profit_factor:<9.2f} | {mdd:<8.2f} | {wfe:<8.2f} | {net_profit:+,.0f} NTD")

print("=" * 90)
