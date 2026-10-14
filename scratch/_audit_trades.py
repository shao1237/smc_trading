# -*- coding: utf-8 -*-
"""稽核回測結果的交易分布。"""
import pandas as pd

df = pd.read_csv(r"D:/Antigravity/smc-trading/scratch/trades_scheme_comparison.csv")
print("總筆數:", len(df))
print("\nScheme 分布:")
print(df.groupby('scheme').size())

print("\n每個方案 signal_level=2 (加倉) 數量:")
for sch, sub in df.groupby('scheme'):
    n2 = (sub['signal_level'] == 2).sum()
    print(f"  {sch}: signal_level=2 = {n2}")

print("\n每個方案進場方向分布:")
for sch, sub in df.groupby('scheme'):
    print(f"  {sch}: {sub['direction'].value_counts().to_dict()}")

print("\n每個方案出場類型分布:")
for sch, sub in df.groupby('scheme'):
    print(f"  {sch}: {sub['exit_type'].value_counts().to_dict()}")