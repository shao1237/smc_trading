# -*- coding: utf-8 -*-
"""按月檢查 5M 趨勢分布 + 跨日 gap 對 BOS 的影響。"""
import os, sys
import pandas as pd
import numpy as np

PROJECT_ROOT = r"D:/Antigravity/smc-trading"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "smc_trader"))
from smc_trader.config import SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT, ATR_MULT
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import resample_to_5m

df = pd.read_csv(os.path.join(PROJECT_ROOT, "data_cache/shioaji_TXFR1_2026-01-01_2026-07-02.csv"), parse_dates=["ts"])
df = df[(df.ts >= "2026-01-01") & (df.ts <= "2026-07-02")].sort_values("ts").reset_index(drop=True)
df5 = resample_to_5m(df).reset_index(drop=True)
df5["month"] = df5["ts"].dt.strftime("%Y-%m")

d = SMCDetector(swing_window_5m=SWING_WINDOW_5M, swing_window_1m=SWING_WINDOW_1M,
                volume_ma_period=VOLUME_MA_PERIOD, volume_mult=VOLUME_MULT, atr_mult=ATR_MULT)
df5p = d.process_5m_structure(df5)

print("每月 trend 分布:")
pivot = df5p.groupby(["month","trend_5m"]).size().unstack(fill_value=0)
print(pivot)

# 檢查跨日 gap：日盤最後一根 與 次日夜盤開盤第一根的價格落差
df5p["day"] = df5p["ts"].dt.date.astype(str)
df5p["hm"] = df5p["ts"].dt.strftime("%H:%M")
# 找出每天 '13:55' 附近的收盤（日盤結束）以及 '08:50'（夜盤下一天）
print("\n樣本：每天 13:45~14:00 的收盤價 vs 隔天 08:40~08:55 開盤價 gap")
# 台指期日盤 08:45~13:45，夜盤 15:00~05:00
for _, grp in df5p.groupby("day"):
    day_close = grp[grp.hm <= "13:50"]
    if len(day_close)==0: continue
    last_close = day_close.sort_values("ts").iloc[-1]
    bb = grp.sort_values("ts")
    # 下一個 session 是當天夜盤 15:00 後，或隔天
    nx = bb[bb.ts > last_close.ts + pd.Timedelta(minutes=70)]
    if len(nx)==0: continue
    next_open = nx.iloc[0]
    gap = next_open.open - last_close.close
    if abs(gap) > 50:
        print(f"  {last_close.ts} close={last_close.close:.0f} → {next_open.ts} open={next_open.open:.0f} gap={gap:+.0f}")

print("\n  (列出 gap>50點 的跨日/跨盤跳空)" )