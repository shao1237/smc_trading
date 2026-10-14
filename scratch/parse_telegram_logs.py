import sys
import os
import re
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DEFAULT_RR, MAX_SL_POINTS

log_path = os.path.join(PROJECT_ROOT, "logs", "monitor_20260724.log")
cache_path = os.path.join(PROJECT_ROOT, "data_cache", "shioaji_TXFR1_2026-07-24_2026-07-25.csv")

if not os.path.exists(cache_path):
    print(f"找不到 K 線快取: {cache_path}")
    sys.exit(1)

df_klines = pd.read_csv(cache_path)
df_klines['ts'] = pd.to_datetime(df_klines['ts'])
df_klines = df_klines.sort_values('ts').reset_index(drop=True)

# 解析 log
sent_signals = []

with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if "訊號觸發，發送 Telegram 通知" in line:
        # 向上搜尋對應的細節
        dt_match = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', line)
        log_dt_str = dt_match.group(1) if dt_match else ""
        
        signal_name = line.split("Telegram 通知:")[-1].strip()
        
        # 找前幾行的價格、OB 資訊
        price = np.nan
        bull_ob = "無"
        bear_ob = "無"
        
        for k in range(max(0, i-10), i):
            prev_line = lines[k]
            if "價格:" in prev_line:
                pm = re.search(r'價格:\s*([0-9.]+)', prev_line)
                if pm:
                    price = float(pm.group(1))
            if "多頭 OB" in prev_line:
                ob_m = re.search(r'多頭 OB\s*:\s*(\[[0-9.\s-]+\]|無)\s*\|\s*空頭 OB\s*:\s*(\[[0-9.\s-]+\]|無)', prev_line)
                if ob_m:
                    bull_ob = ob_m.group(1)
                    bear_ob = ob_m.group(2)
        
        sent_signals.append({
            'log_time': log_dt_str,
            'signal_name': signal_name,
            'price': price,
            'bull_ob': bull_ob,
            'bear_ob': bear_ob,
            'line_idx': i
        })

print(f"==========================================================================================")
print(f"        2026-07-24 實時 Telegram 推播紀錄與後續行情勝率精算 (共 {len(sent_signals)} 筆推播)        ")
print(f"==========================================================================================")

trades_tracked = []

for idx, sig in enumerate(sent_signals, 1):
    log_ts = pd.to_datetime(sig['log_time'])
    is_bull = "多頭" in sig['signal_name'] or "sweep low" in sig['signal_name'].lower() or "bullish" in sig['signal_name'].lower()
    is_bear = "空頭" in sig['signal_name'] or "sweep high" in sig['signal_name'].lower() or "bearish" in sig['signal_name'].lower()
    
    direction = "LONG" if is_bull else ("SHORT" if is_bear else "UNKNOWN")
    
    # 提取 OB 邊界計算建議進場與停損價
    entry_p = np.nan
    sl_p = np.nan
    
    if direction == "LONG" and sig['bull_ob'] != "無":
        m = re.search(r'\[([0-9.]+)\s*-\s*([0-9.]+)\]', sig['bull_ob'])
        if m:
            l_val, h_val = float(m.group(1)), float(m.group(2))
            entry_p = h_val
            sl_p = l_val
    elif direction == "SHORT" and sig['bear_ob'] != "無":
        m = re.search(r'\[([0-9.]+)\s*-\s*([0-9.]+)\]', sig['bear_ob'])
        if m:
            l_val, h_val = float(m.group(1)), float(m.group(2))
            entry_p = l_val
            sl_p = h_val
            
    if np.isnan(entry_p) or np.isnan(sl_p):
        print(f"推播 #{idx} [{sig['log_time']}] {sig['signal_name']} @ 現價 {sig['price']} -> 無法解析出對應 OB，跳過追蹤。")
        continue

    # 計算風控點數
    if direction == "LONG":
        sl_pts = entry_p - sl_p
        if sl_pts <= 5.0:
            sl_p = entry_p - 20.0
            sl_pts = 20.0
        elif sl_pts > MAX_SL_POINTS:
            sl_p = entry_p - MAX_SL_POINTS
            sl_pts = MAX_SL_POINTS
        tp_p = entry_p + sl_pts * DEFAULT_RR
    else:
        sl_pts = sl_p - entry_p
        if sl_pts <= 5.0:
            sl_p = entry_p + 20.0
            sl_pts = 20.0
        elif sl_pts > MAX_SL_POINTS:
            sl_p = entry_p + MAX_SL_POINTS
            sl_pts = MAX_SL_POINTS
        tp_p = entry_p - sl_pts * DEFAULT_RR
        
    # 追蹤後續 K 線看看是否觸及進場價，以及觸及後的 TP/SL 結果
    df_future = df_klines[df_klines['ts'] >= log_ts].copy()
    
    status = "未成交 (未觸及進場價)"
    fill_time = None
    exit_time = None
    pnl_pts = 0.0
    pnl_ntd = 0.0
    
    is_filled = False
    
    for _, r in df_future.iterrows():
        # 1. 檢查是否觸及限價委託進場
        if not is_filled:
            if direction == "LONG" and r['low'] <= entry_p:
                is_filled = True
                fill_time = r['ts']
            elif direction == "SHORT" and r['high'] >= entry_p:
                is_filled = True
                fill_time = r['ts']
        else:
            # 2. 已成交，檢查停損 / 停利
            if direction == "LONG":
                if r['low'] <= sl_p:
                    status = "🔴 停損虧損"
                    exit_time = r['ts']
                    pnl_pts = -sl_pts
                    pnl_ntd = pnl_pts * 50.0
                    break
                elif r['high'] >= tp_p:
                    status = "🟢 停利大獲利"
                    exit_time = r['ts']
                    pnl_pts = sl_pts * DEFAULT_RR
                    pnl_ntd = pnl_pts * 50.0
                    break
            elif direction == "SHORT":
                if r['high'] >= sl_p:
                    status = "🔴 停損虧損"
                    exit_time = r['ts']
                    pnl_pts = -sl_pts
                    pnl_ntd = pnl_pts * 50.0
                    break
                elif r['low'] <= tp_p:
                    status = "🟢 停利大獲利"
                    exit_time = r['ts']
                    pnl_pts = sl_pts * DEFAULT_RR
                    pnl_ntd = pnl_pts * 50.0
                    break
                    
    trades_tracked.append({
        'idx': idx,
        'time': sig['log_time'],
        'signal': sig['signal_name'],
        'dir': direction,
        'price': sig['price'],
        'entry_p': entry_p,
        'sl_p': sl_p,
        'tp_p': tp_p,
        'status': status,
        'fill_time': fill_time,
        'exit_time': exit_time,
        'pnl_pts': pnl_pts,
        'pnl_ntd': pnl_ntd
    })
    
    print(f"推播 #{idx:<2} [{sig['log_time']}] {sig['signal_name']}")
    print(f"  👉 建議限價: {entry_p:.1f} | 停損: {sl_p:.1f} | 停利: {tp_p:.1f}")
    if is_filled:
        print(f"  ⚡ 追蹤結果: {status} | 成交時間: {fill_time.strftime('%H:%M:%S')} | 出場: {exit_time.strftime('%H:%M:%S') if exit_time else '持倉中/收盤'} | 損益: {pnl_pts:+.1f} 點 ({pnl_ntd:+,.0f} NTD)\n")
    else:
        print(f"  ⏳ 追蹤結果: {status} (價格未反踩進場位)\n")

print("=" * 90)

# 計算 TG 推播成交單的總勝率與累積損益
filled_trades = [t for t in trades_tracked if t['status'] != "未成交 (未觸及進場價)"]
if filled_trades:
    wins = [t for t in filled_trades if t['pnl_ntd'] > 0]
    total_pnl = sum([t['pnl_ntd'] for t in filled_trades])
    win_rate = (len(wins) / len(filled_trades)) * 100
    print(f"【7/24 Telegram 推播真實戰績總結】")
    print(f"  總發送推播 : {len(sent_signals)} 筆")
    print(f"  實際觸發成交 : {len(filled_trades)} 筆 (其餘未反踩進場點)")
    print(f"  成交勝率     : {win_rate:.2f}% (獲利: {len(wins)} 筆, 虧損: {len(filled_trades)-len(wins)} 筆)")
    print(f"  累積總損益   : {total_pnl:+,.0f} NTD")
else:
    print("所有推播訊號後續均未觸及限價委託進場點。")

print("=" * 90)
