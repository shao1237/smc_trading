# -*- coding: utf-8 -*-
"""
重新彙總：以「完整交易」(entry_time 配對 grouping) 統計三方案，
並對齊回測基礎：確認開倉口數、交易日技巧。
"""
import pandas as pd
import numpy as np

df = pd.read_csv(r"D:/Antigravity/smc-trading/scratch/trades_scheme_comparison.csv")

# trade 記錄是「每筆平倉」(qty=本次平倉口數)。用 entry_time 當完整交易鍵。
# 實際開倉口數：從 entry_time 出現的次數與 qty 推估。
print("=== 完整進出交易 (group by scheme+entry_time) ===")
for sch, sub in df.groupby('scheme'):
    grp = sub.groupby(['entry_time','direction','entry_price']).agg(
        total_qty=('qty','sum'),
        total_pnl=('pnl','sum'),
        first_exit=('exit_type','first'),
        last_exit=('exit_type','last'),
        n_chunks=('qty','size'),
    ).reset_index()
    wins = (grp.total_pnl>0).sum()
    losses = (grp.total_pnl<0).sum()
    net = grp.total_pnl.sum()
    gp = grp[grp.total_pnl>0].total_pnl.sum()
    gl = abs(grp[grp.total_pnl<0].total_pnl.sum())
    print(f"\n{sch}: 完整交易 {len(grp)} 筆 | 淨損益 {net:+,.0f} | 勝率 {wins/(wins+losses)*100:.1f}% | PF {gp/gl if gl>0 else float('inf'):.2f}")
    print(f"   開倉口數分布: {grp.total_qty.value_counts().to_dict()}")
    print(f"   出場類型分布(首筆): {grp.first_exit.value_counts().to_dict()}")
    print(f"   平均每筆盈虧: {grp.total_pnl.mean():+,.0f} | 中位數: {grp.total_pnl.median():+,.0f}")