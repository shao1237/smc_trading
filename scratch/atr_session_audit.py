"""Quantify ATR contamination at trading-session boundaries in cached bars."""
from pathlib import Path
import sys, types
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
dotenv = types.ModuleType("dotenv"); dotenv.load_dotenv = lambda *a, **k: False
sys.modules.setdefault("dotenv", dotenv)
sys.modules.setdefault("shioaji", types.ModuleType("shioaji"))
import numpy as np
import pandas as pd
from smc_trader.data_provider import resample_to_5m

src = pd.read_csv(ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-07-02.csv", parse_dates=["ts"])
src = src.drop_duplicates("ts").sort_values("ts")
bars = resample_to_5m(src)
times = bars.ts
session_type = np.where((times.dt.hour * 60 + times.dt.minute >= 525) & (times.dt.hour * 60 + times.dt.minute <= 825), "Day", "Night")
gap_min = times.diff().dt.total_seconds().div(60)
session_start = (gap_min > 15) | (pd.Series(session_type, index=bars.index) != pd.Series(session_type, index=bars.index).shift(1))
prev_naive = bars.close.shift(1)
prev_type = bars.groupby(session_type).close.shift(1)
session_id = session_start.cumsum()
prev_block = bars.groupby(session_id).close.shift(1)
tr_range = bars.high - bars.low
def tr(prev):
    return pd.concat([tr_range, (bars.high-prev).abs(), (bars.low-prev).abs()], axis=1).max(axis=1)
tr_naive, tr_type, tr_block = tr(prev_naive), tr(prev_type), tr(prev_block)
atr_naive = tr_naive.rolling(14, min_periods=1).mean()
atr_block = tr_block.groupby(session_id).rolling(14, min_periods=1).mean().reset_index(level=0, drop=True)
buf_naive = (atr_naive).clip(10, 40)
buf_block = (atr_block).clip(10, 40)
boundary = gap_min > 15
print(f"5m bars={len(bars)} boundary gaps>15m={int(boundary.sum())}; 5m TR naive > session-block TR on boundary={int((tr_naive[boundary] > tr_block[boundary]).sum())}")
for name, x in [("naive_all", tr_naive), ("group_day_night", tr_type), ("reset_each_session", tr_block)]:
    print(f"{name}: TR median={x.median():.2f}, p95={x.quantile(.95):.2f}, max={x.max():.2f}, >100pt={(x>100).mean()*100:.2f}%")
print(f"ATR buffer at 40pt cap: naive={(buf_naive>=40).mean()*100:.2f}% vs reset_each_session={(buf_block>=40).mean()*100:.2f}%")
rows = pd.DataFrame({"ts":times, "gap_min":gap_min, "session_type":session_type, "tr_naive":tr_naive, "tr_by_type":tr_type, "tr_by_session":tr_block, "atr_naive":atr_naive, "atr_by_session":atr_block})
bad = rows[boundary].sort_values("tr_naive", ascending=False).head(12)
print("largest boundary TR rows:")
print(bad.to_string(index=False, formatters={c:(lambda v: f"{v:.1f}") for c in ["gap_min","tr_naive","tr_by_type","tr_by_session","atr_naive","atr_by_session"]}))
