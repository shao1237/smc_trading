import sys
from pathlib import Path
import pandas as pd
import numpy as np

# 設定專案根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester
from smc_trader.config import DATA_CACHE_DIR

# 載入數據
cache_file = Path(DATA_CACHE_DIR) / "shioaji_TXFR1_2026-06-25_2026-07-02.csv"
if not cache_file.exists():
    print("找不到快取數據！")
    sys.exit(1)

df_1m = pd.read_csv(cache_file)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

# 測試不同的 ATR 門檻倍數
atr_candidates = np.arange(0.5, 1.6, 0.05)
results = []

print("開始進行 ATR 波動率門檻最佳化網格搜索...")
print("=" * 70)
print(f"{'ATR Mult':<10} | {'Trades':<6} | {'Win Rate %':<10} | {'Real R:R':<8} | {'MDD %':<7} | {'Net Profit':<12}")
print("-" * 70)

for am in atr_candidates:
    # 使用當前 ATR 參數偵測特徵
    detector = SMCDetector(volume_mult=1.3, atr_mult=am)
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)
    
    # 執行回測
    backtester = Backtester()
    trades, _ = backtester.run(df_1m_proc)
    
    # 計算指標
    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = (len(wins) / total_trades) * 100
        
        avg_gain = np.mean([t['pnl'] for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t['pnl'] for t in losses])) if losses else 0
        real_rr = avg_gain / avg_loss if avg_loss > 0 else 0
        net_profit = sum([t['pnl'] for t in trades])
        
        # 計算 MDD
        df_eq = pd.DataFrame(backtester.equity_curve)
        df_eq['peak'] = df_eq['equity'].cummax()
        mdd = ((df_eq['peak'] - df_eq['equity']) / df_eq['peak'] * 100).max()
    else:
        win_rate = 0.0
        real_rr = 0.0
        net_profit = 0.0
        mdd = 0.0
        
    results.append({
        'atr_mult': am,
        'trades': total_trades,
        'win_rate': win_rate,
        'real_rr': real_rr,
        'mdd': mdd,
        'net_profit': net_profit
    })
    print(f"{am:<10.2f} | {total_trades:<6} | {win_rate:<10.2f} | {real_rr:<8.2f} | {mdd:<7.2f} | {net_profit:+,.0f} NTD")

print("=" * 70)
# 尋找淨損益最優的參數 (若淨損益相同，取 MDD 最低的)
best_res = max(results, key=lambda x: (x['net_profit'], -x['mdd']))
print(f"最優 ATR 門檻參數為: {best_res['atr_mult']:.2f} 倍")
print(f"  交易總數: {best_res['trades']} 筆")
print(f"  勝率    : {best_res['win_rate']:.2f}%")
print(f"  實際 R:R: {best_res['real_rr']:.2f}")
print(f"  最大回撤: {best_res['mdd']:.2f}%")
print(f"  淨損益  : {best_res['net_profit']:+,.0f} NTD")
