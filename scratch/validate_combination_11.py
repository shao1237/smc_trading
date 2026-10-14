import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, DEFAULT_RR, MAX_SL_POINTS
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator
import matplotlib.pyplot as plt

print("正在加載半年歷史數據 (2026-01-01 至 2026-07-02)...")
cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2026-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

detector = SMCDetector(pullback_buffer_pts=20.0, atr_mult=0.90)
df_5m_p = detector.process_5m_structure(df_5m)
df_1m_p = detector.process_1m_signals(df_1m, df_5m_p)

# 執行組合 #11 專屬回測 (B 一階段現價 + C 全天無限制 + A 嚴格對齊 5M BOS)
def run_combination_11(df_1m_proc):
    trades = []
    position = None
    balance = 1000000.0
    initial_capital = 1000000.0
    slippage = 1.0
    commission = 50.0
    point_value = 50.0
    max_sl_pts = 80.0
    default_rr = 4.8
    
    n = len(df_1m_proc)
    equity_records = [{'ts': df_1m_proc.iloc[0]['ts'], 'equity': initial_capital}]
    
    for i in range(n - 1):
        bar = df_1m_proc.iloc[i].to_dict()
        ts = bar['ts']
        close = bar['close']
        high = bar['high']
        low = bar['low']
        trend_5m = bar['trend_5m']
        bar_time = ts.time()
        
        # 1. 檢查持倉出場
        if position is not None:
            dir_mult = 1 if position['direction'] == 'LONG' else -1
            closed = False
            exit_price = 0.0
            exit_type = ""
            
            if position['direction'] == 'LONG':
                if low <= position['sl']:
                    exit_price = position['sl']
                    exit_type = "SL"
                    closed = True
                elif high >= position['tp']:
                    exit_price = position['tp']
                    exit_type = "TP"
                    closed = True
            else:
                if high >= position['sl']:
                    exit_price = position['sl']
                    exit_type = "SL"
                    closed = True
                elif low <= position['tp']:
                    exit_price = position['tp']
                    exit_type = "TP"
                    closed = True
                    
            if not closed and (datetime.time(13, 30) <= bar_time <= datetime.time(13, 45)):
                exit_price = close
                exit_type = "ISQ"
                closed = True
                
            if closed:
                gross_pts = (exit_price - position['entry_price']) * dir_mult
                net_pts = gross_pts - (2.0 * slippage)
                net_pnl = net_pts * point_value - (2.0 * commission)
                balance += net_pnl
                equity_records.append({'ts': ts, 'equity': balance})
                
                trades.append({
                    'direction': position['direction'],
                    'entry_type': position['entry_type'],
                    'entry_time': position['entry_time'],
                    'entry_price': position['entry_price'],
                    'exit_time': ts,
                    'exit_price': exit_price,
                    'exit_type': exit_type,
                    'gross_points': gross_pts,
                    'net_points': net_pts,
                    'pnl': net_pnl,
                    'balance': balance
                })
                position = None
                
        if position is not None:
            continue
            
        if 'is_volatile' in bar and not bar['is_volatile']:
            continue
            
        # A 嚴格對齊 (多頭只需 5M BULLISH)
        if trend_5m == "BULLISH":
            is_sig = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
            if is_sig:
                entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                ob_low = bar['bullish_ob_low']
                sl_price = ob_low if not np.isnan(ob_low) else (bar['confirmed_sl_1m'] if not np.isnan(bar['confirmed_sl_1m']) else low - 15.0)
                
                next_open = df_1m_proc.iloc[i+1]['open']
                if next_open > sl_price:
                    sl_pts = next_open - sl_price
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open - 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open - max_sl_pts, max_sl_pts
                    tp_price = next_open + sl_pts * default_rr
                    position = {
                        'direction': 'LONG', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp': tp_price, 'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }

        elif trend_5m == "BEARISH":
            is_sig = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
            if is_sig:
                entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                ob_high = bar['bearish_ob_high']
                sl_price = ob_high if not np.isnan(ob_high) else (bar['confirmed_sh_1m'] if not np.isnan(bar['confirmed_sh_1m']) else high + 15.0)
                
                next_open = df_1m_proc.iloc[i+1]['open']
                if next_open < sl_price:
                    sl_pts = sl_price - next_open
                    if sl_pts <= 5.0: sl_price, sl_pts = next_open + 20.0, 20.0
                    if sl_pts > max_sl_pts: sl_price, sl_pts = next_open + max_sl_pts, max_sl_pts
                    tp_price = next_open - sl_pts * default_rr
                    position = {
                        'direction': 'SHORT', 'entry_type': entry_type, 'entry_price': next_open,
                        'sl': sl_price, 'tp': tp_price, 'entry_time': df_1m_proc.iloc[i+1]['ts']
                    }

    return trades, pd.DataFrame(equity_records)

print("正在對組合 #11 執行高精度回測...")
trades_11, df_eq_11 = run_combination_11(df_1m_p)

print(f"回測完成！共產出 {len(trades_11)} 筆真實交易紀錄。")

print("\n" + "=" * 90)
print("             【組合 #11 (全天高頻獲利型)】4 大高階學術統計學檢定 (半年大數據)             ")
print("=" * 90)

validator = StatsValidator()

# 1. MCPT 蒙地卡羅檢定
mcpt_res = validator.run_mcpt(trades_11, num_permutations=1000)
# 2. Bootstrap 信賴區間
boot_res = validator.run_bootstrap_ci(trades_11, num_bootstrap=1000)
# 3. Bonferroni 校正
bonf_res = validator.run_bonferroni(mcpt_res['p_value'], num_tests=10)
# 4. Walk-Forward 分析
wfa_res = validator.run_walk_forward(df_1m, df_5m, num_folds=3)

# 繪製並保存學術圖表
reports_dir = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(reports_dir, exist_ok=True)
charts_path = os.path.join(reports_dir, "validation_charts.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sim_pnls = mcpt_res['distribution']
actual_pnl = mcpt_res['real_profit']
axes[0].hist(sim_pnls, bins=30, color='skyblue', edgecolor='black', alpha=0.7, label='Random Simulations')
axes[0].axvline(actual_pnl, color='red', linestyle='--', linewidth=2, label=f'Actual PnL ({actual_pnl:+,.0f})')
axes[0].set_title(f"MCPT Monte Carlo Permutation (p={mcpt_res['p_value']:.4f})")
axes[0].set_xlabel("PnL (NTD)")
axes[0].set_ylabel("Frequency")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

boot_pnls = boot_res['distribution']
axes[1].hist(boot_pnls, bins=30, color='lightgreen', edgecolor='black', alpha=0.7, label='Bootstrap Samples')
axes[1].axvline(boot_res['low_ci'], color='orange', linestyle='--', linewidth=2, label=f'95% Lower ({boot_res["low_ci"]:+,.0f})')
axes[1].axvline(boot_res['high_ci'], color='green', linestyle='--', linewidth=2, label=f'95% Upper ({boot_res["high_ci"]:+,.0f})')
axes[1].set_title("Bootstrap 95% Confidence Interval")
axes[1].set_xlabel("PnL (NTD)")
axes[1].set_ylabel("Frequency")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(charts_path, dpi=300)
plt.close()

print(f"1. MCPT 蒙地卡羅排列檢定  : p-value = {mcpt_res['p_value']:.4f} | (通過門檻 p < 0.05: {mcpt_res['passed']})")
print(f"2. Bonferroni 校正門檻     : alpha = {bonf_res['adjusted_alpha']:.4f}  | (通過 Bonferroni 嚴格門檻: {bonf_res['passed']})")
print(f"3. Walk-Forward (WFE 效率) : {wfa_res['wfe']:.2f}%               | (通過門檻 WFE > 50%: {wfa_res['passed']})")
print(f"4. Bootstrap 95% 信賴區間 : [{boot_res['low_ci']:+,.0f}, {boot_res['high_ci']:+,.0f}] NTD | (通過下限 > 0: {boot_res['passed']})")
print("-" * 90)

print("\n【 Walk-Forward (WFA) 3-Fold 推進細節】")
for fold in wfa_res['folds']:
    print(f"  Fold {fold['fold']}: IS 最優 R:R={fold['is_optimal_rr']} (IS獲利: {fold['is_profit']:+,.0f} NTD) | OOS 實戰損益: {fold['oos_profit']:+,.0f} NTD")

print("=" * 90)
