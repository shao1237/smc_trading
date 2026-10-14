# -*- coding: utf-8 -*-
"""
方案 A/B 比較回測驅動腳本
================================
比較同一份 2026-01~08 台指期數據下，
  1. Baseline ：現行行為 (SL1/SL2 同共用 max_sl_points=80，加碼覆蓋整個部位)
  2. 方案A     ：SL2 獨立封頂放寬到 200 點 (max_sl2_points=200)
  3. 方案B     ：加碼開獨立倉位 (addon_independent_legs=True)，原單不受影響
輸出：各方案的重要統計 + 明確對照表
"""
import os
import sys
import glob
import datetime
import pandas as pd
import numpy as np

# 將專案根目錄加入 path (本檔位於 <root>/scratch/ 下)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "smc_trader"))

from smc_trader.config import (
    INITIAL_CAPITAL, FUTURES_POINT_VALUE, SLIPPAGE_POINTS, COMMISSION_FEE,
    DEFAULT_RR, MAX_PENDING_BARS, MAX_SL_POINTS,
    SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT,
    ATR_MULT
)
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import resample_to_5m
from smc_trader.backtester import Backtester


def load_and_merge_1m(start="2026-01-01", end="2026-08-31"):
    """讀取 data_cache 下所有 CSV，合併、去重、排序、裁剪到 [start, end]。"""
    cache_dir = os.path.join(PROJECT_ROOT, "data_cache")
    frames = []
    for f in sorted(glob.glob(os.path.join(cache_dir, "shioaji_TXFR1_*.csv"))):
        try:
            df = pd.read_csv(f, parse_dates=["ts"])
            frames.append(df)
            print(f"  [+] 載入 {os.path.basename(f)}: {len(df)} 根 | {df.ts.min()} ~ {df.ts.max()}")
        except Exception as e:
            print(f"  [!] 跳過 {os.path.basename(f)}: {e}")

    if not frames:
        raise RuntimeError("沒有任何 CSV 可載入")

    merged = pd.concat(frames, ignore_index=True)
    merged["ts"] = pd.to_datetime(merged["ts"])
    # 去重（同時間戳取最後一份，但保留完整列）
    merged = merged.drop_duplicates(subset=["ts"], keep="last")
    merged = merged.sort_values("ts").reset_index(drop=True)
    # 只保留合法 OHLC，避免 NaN
    merged = merged.dropna(subset=["open", "high", "low", "close"])

    mask = (merged["ts"] >= pd.Timestamp(start)) & (merged["ts"] <= pd.Timestamp(end))
    merged = merged[mask].reset_index(drop=True)

    # 移除跨日 gap 過大的異常區段造成的離群值（保留原始資料，只印統計）
    print(f"\n  合併後 1M 資料: {len(merged)} 根 | {merged.ts.min()} ~ {merged.ts.max()}")
    return merged


def prepare_features(df_1m):
    """用 SMCDetector 產出 5M 結構 + 1M 訊號欄位（新版 backtester 需要）。"""
    df_1m = df_1m.copy().sort_values("ts").reset_index(drop=True)

    df_5m = resample_to_5m(df_1m).copy().reset_index(drop=True)

    detector = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_mult=ATR_MULT,
    )
    df_5m_processed = detector.process_5m_structure(df_5m)

    df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)

    # 檢查必要欄位
    required = ["trend_5m", "mss_bullish", "mss_bearish", "cisd_bullish", "cisd_bearish",
                "sweep_low", "sweep_high", "is_volatile",
                "bullish_ob_low", "bullish_ob_high", "bearish_ob_low", "bearish_ob_high",
                "leg_low_1m", "leg_high_1m", "confirmed_sl_1m", "confirmed_sh_1m"]
    missing = [c for c in required if c not in df_1m_processed.columns]
    if missing:
        raise RuntimeError(f"特徵欄位缺失: {missing}")

    signal_counts = {
        "mss_bullish": int(df_1m_processed["mss_bullish"].sum()),
        "mss_bearish": int(df_1m_processed["mss_bearish"].sum()),
        "cisd_bullish": int(df_1m_processed["cisd_bullish"].sum()),
        "cisd_bearish": int(df_1m_processed["cisd_bearish"].sum()),
        "sweep_low": int(df_1m_processed["sweep_low"].sum()),
        "sweep_high": int(df_1m_processed["sweep_high"].sum()),
    }
    trend_counts = df_1m_processed["trend_5m"].value_counts().to_dict()
    return df_1m_processed, signal_counts, trend_counts


def summarize(trades, label):
    """從 trades 彙整統計。"""
    if not trades:
        return {"label": label, "n_trades": 0, "net_profit": 0.0}

    df = pd.DataFrame(trades)
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]
    net = df["pnl"].sum()
    gross_win = wins["pnl"].sum() if len(wins) else 0.0
    gross_loss = abs(losses["pnl"].sum()) if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    n_addon = int(("signal_level" in df.columns) and (df["signal_level"] == 2).sum())

    # 依 exit_type 分類
    type_counts = df["exit_type"].value_counts().to_dict()

    stats = {
        "label": label,
        "n_trades": len(df),
        "n_addon_entries": 0,  # 由 addon 觸發的獨立倉位/覆蓋數（以 signal_level=2 的掛單計）
        "net_profit": net,
        "win_rate": (len(wins) / len(df) * 100) if len(df) else 0,
        "profit_factor": pf,
        "avg_pnl": df["pnl"].mean(),
        "total_points": df["net_points"].sum(),
        "exit_types": type_counts,
    }
    return stats


def run_backtest(df_feat, label, **kwargs):
    """跑單一方案的回測。"""
    bt = Backtester(
        initial_capital=INITIAL_CAPITAL,
        point_value=FUTURES_POINT_VALUE,
        slippage=SLIPPAGE_POINTS,
        commission=COMMISSION_FEE,
        default_rr=DEFAULT_RR,
        max_pending_bars=MAX_PENDING_BARS,
        max_sl_points=MAX_SL_POINTS,
        time_filter=False,
        entry_mode="market",
        sl_mode="two_stage",
        tp_mode="two_stage",
        isq_mode=False,
        add_on_mode=True,
        **kwargs
    )
    trades, _ = bt.run(df_feat)
    stats = summarize(trades, label)
    stats["kwargs"] = kwargs
    return stats, trades


def main():
    # 1. 載入合併 2026-01~08 數據
    print("=" * 72)
    print("讀取並合併 2026-01~08 台指期 1M 數據...")
    print("=" * 72)
    df_1m = load_and_merge_1m("2026-01-01", "2026-08-31")

    # 2. 產出特徵
    print("\n產生 SMC 結構與訊號特徵（5M BOS 趨勢 + 1M MSS/CISD/Sweep）...")
    df_feat, sig_counts, trend_counts = prepare_features(df_1m)
    print(f"  [訊號總量] {sig_counts}")
    print(f"  [5M趨勢分布] {trend_counts}")

    # 3. 執行三方案回測
    configs = [
        ("Baseline(現況)", {"addon_independent_legs": False, "max_sl2_points": None}),
        ("方案A(SL2@200)", {"addon_independent_legs": False, "max_sl2_points": 200.0}),
        ("方案B(加倉獨立)", {"addon_independent_legs": True, "max_sl2_points": None}),
    ]

    results = {}
    all_trades = {}
    for label, cfg in configs:
        print(f"\n\n{'='*72}\n執行回測: {label}  {cfg}\n{'='*72}")
        stats, trades = run_backtest(df_feat, label, **cfg)
        results[label] = stats
        all_trades[label] = trades
        print(f"  交易數: {stats['n_trades']} | 淨損益: {stats['net_profit']:+,.0f} NTD | "
              f"勝率: {stats['win_rate']:.1f}% | PF: {stats['profit_factor']:.2f} | "
              f"總點數: {stats['total_points']:+,.0f}")
        print(f"  出場分布: {stats['exit_types']}")

    # 4. 產出比較報告
    print("\n\n" + "=" * 72)
    print("                       三方案績效比較總表                ")
    print("=" * 72)
    header = f"{'方案':<22}{'交易數':>8}{'淨損益(NTD)':>16}{'勝率%':>9}{'PF':>8}{'總點數':>12}"
    print(header)
    print("-" * len(header))
    for label, s in results.items():
        print(f"{label:<22}{s['n_trades']:>8}{s['net_profit']:>16,.0f}{s['win_rate']:>9.1f}{s['profit_factor']:>8.2f}{s['total_points']:>12,.0f}")

    # 每個方案的逐筆交易摘要寫入 CSV 供審核
    out_csv = os.path.join(PROJECT_ROOT, "scratch", "trades_scheme_comparison.csv")
    rows = []
    for label, trades in all_trades.items():
        for t in trades:
            rows.append({
                "scheme": label, "direction": t["direction"],
                "entry_time": t["entry_time"], "entry_price": t["entry_price"],
                "exit_time": t["exit_time"], "exit_price": t["exit_price"],
                "exit_type": t["exit_type"], "qty": t["qty"],
                "pnl": t["pnl"], "signal_level": t.get("signal_level"),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n詳細逐筆交易已儲存至: {out_csv}")

    print("\n完成。")


if __name__ == "__main__":
    main()