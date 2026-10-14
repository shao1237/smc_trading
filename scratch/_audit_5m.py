# -*- coding: utf-8 -*-
"""稽核 5M 結構趨勢分布是否異常（跨日 gap 檢查）。"""
import os, sys
import pandas as pd
import numpy as np

PROJECT_ROOT = r"D:/Antigravity/smc-trading"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "smc_trader"))

from smc_trader.config import SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT, ATR_MULT
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import resample_to_5m

# 載入合併後的主數據集（只來自 2026 大檔 + 近期），不混用重疊檔避免 dup
df = pd.read_csv(os.path.join(PROJECT_ROOT, "data_cache/shioaji_TXFR1_2026-01-01_2026-07-02.csv"), parse_dates=["ts"])
print("主數據集:", len(df), df.ts.min(), df.ts.max())

df = df[(df.ts >= "2026-01-01") & (df.ts <= "2026-07-02")].sort_values("ts").reset_index(drop=True)
df5 = resample_to_5m(df).reset_index(drop=True)
print("5M K線數:", len(df5))

d = SMCDetector(swing_window_5m=SWING_WINDOW_5M, swing_window_1m=SWING_WINDOW_1M,
                volume_ma_period=VOLUME_MA_PERIOD, volume_mult=VOLUME_MULT, atr_mult=ATR_MULT)
df5p = d.process_5m_structure(df5)
print("\n5M trend 分布:")
print(df5p["trend_5m"].value_counts().to_dict())

# 檢查 BULLISH 連續段是否異常（是否整段重疊夜盤/日盤都算）
print("\n按日期看 trend 分布（範例12天）:")
df5p["day"] = df5p["ts"].dt.date.astype(str)
pivot = df5p.groupby(["day", "trend_5m"]).size().unstack(fill_value=0).tail(12)
print(pivot)

# 近期的 7-14 和 7-24 檔單獨檢查
print("\n=== 7-14===")
df2 = pd.read_csv(os.path.join(PROJECT_ROOT, "data_cache/shioaji_TXFR1_2026-07-14_2026-07-15.csv"), parse_dates=["ts"])
df25 = resample_to_5m(df2).reset_index(drop=True)
df25p = d.process_5m_structure(df25)
print(df25p["trend_5m"].value_counts().to_dict())

print("\n=== 7-24~8-6 ===")
df3 = pd.read_csv(os.path.join(PROJECT_ROOT, "data_cache/shioaji_TXFR1_2026-07-24_2026-08-06.csv"), parse_dates=["ts"])
df35 = resample_to_5m(df3).reset_index(drop=True)
df35p = d.process_5m_structure(df35)
print(df35p["trend_5m"].value_counts().to_dict())