# -*- coding: utf-8 -*-
"""檢查方案B 是否有 qty=1 的獨立加倉頭寸。"""
import pandas as pd
df = pd.read_csv(r"D:/Antigravity/smc-trading/scratch/trades_scheme_comparison.csv")
for sch, sub in df.groupby('scheme'):
    q1 = (sub['qty'] == 1).sum()
    q2 = (sub['qty'] == 2).sum()
    qother = (sub['qty'] > 2).sum()
    print(f"{sch}: qty=1 → {q1} 筆, qty=2 → {q2} 筆, qty>2 → {qother} 筆")

# 方案B 若加倉獨立頭寸，應該有一批 qty=1 的交易
print("\n方案B 的 qty=1 交易樣本:")
b1 = df[(df.scheme=='方案B(加倉獨立)') & (df.qty==1)]
print(b1.head(10).to_string() if len(b1) else "  沒有 qty=1")