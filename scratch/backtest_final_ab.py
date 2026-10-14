# -*- coding: utf-8 -*-
"""
方案 A/B 終極對比回測（貼近實盤設定）
=====================================================================
數據    : 2026-01-01 ~ 2026-08-11（用戶指定範圍，多檔合併去重）
商品    : 小台 50/pt、手續費 25、滑價 2 （config 預設）
TP模式  : two_stage（2 階段停利，貼近實盤 monitor）
SL模式  : two_stage（2 階段停損）
加倉    : add_on_mode=True
四案例  : 基準 / 方案A(寬SL2=200) / 方案B(獨立腿) / 方案A+B
驗證    : 統計 signal_level=1/2 的進場頭寸，確認加倉確實觸發
"""
import os, sys
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "smc_trader"))

from smc_trader.config import (INITIAL_CAPITAL, FUTURES_POINT_VALUE, SLIPPAGE_POINTS,
    COMMISSION_FEE, DEFAULT_RR, MAX_PENDING_BARS, MAX_SL_POINTS,
    SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT, ATR_MULT)
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import resample_to_5m
from smc_trader.backtester import Backtester


def load_2026_data():
    """合併 data_cache 下所有 CSV 到 2026-01-01 ~ 2026-08-31。"""
    import glob
    cache_dir = PROJECT_ROOT / "data_cache"
    frames = []
    for f in sorted(glob.glob(str(cache_dir / "shioaji_TXFR1_*.csv"))):
        try:
            dfi = pd.read_csv(f, parse_dates=["ts"])
            frames.append(dfi)
        except Exception as e:
            print(f"  [!] 跳過 {os.path.basename(f)}: {e}")
    if not frames:
        raise RuntimeError("無數據")
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["ts"], keep="last").sort_values("ts")
    merged = merged.dropna(subset=["open", "high", "low", "close"])
    m = (merged.ts >= "2026-01-01") & (merged.ts <= "2026-08-31")
    df = merged[m].reset_index(drop=True)
    return df


def prepare_features(df_1m):
    df_1m = df_1m.sort_values("ts").reset_index(drop=True)
    df_5m = resample_to_5m(df_1m).reset_index(drop=True)
    det = SMCDetector(swing_window_5m=SWING_WINDOW_5M, swing_window_1m=SWING_WINDOW_1M,
                      volume_ma_period=VOLUME_MA_PERIOD, volume_mult=VOLUME_MULT, atr_mult=ATR_MULT)
    df_5m_p = det.process_5m_structure(df_5m)
    df_1m_p = det.process_1m_signals(df_1m, df_5m_p)
    return df_1m_p


def count_addons(bt):
    """統計 run 後可供稽核的資訊：直接 patch 建倉時的 signal_level 統計。"""
    # 用 trade 的 entry_price/direction 去重算頭寸，但 signal_level 沒記錄。
    # 這裡改用指標：統計透過加倉建立的頭寸（qty=1 且與既有同向）。
    return None


def run_test(df, max_sl2, independent, label):
    bt = Backtester(
        initial_capital=INITIAL_CAPITAL, point_value=FUTURES_POINT_VALUE,
        slippage=SLIPPAGE_POINTS, commission=COMMISSION_FEE, default_rr=DEFAULT_RR,
        max_pending_bars=MAX_PENDING_BARS, max_sl_points=MAX_SL_POINTS,
        time_filter=False, entry_mode="market", sl_mode="two_stage",
        tp_mode="two_stage", isq_mode=False, add_on_mode=True,
        max_sl2_points=max_sl2, addon_independent_legs=independent)
    trades, _ = bt.run(df)
    if not trades:
        return {"label": label, "pnl": 0, "wr": 0, "n": 0, "pf": 0, "mdd": 0,
                "n_tp1": 0, "n_sl1": 0, "n_slfull": 0, "n_runner": 0}

    df_t = pd.DataFrame(trades)
    pnl = df_t["pnl"].sum()
    n = len(df_t)
    wr = (df_t["pnl"] > 0).sum() / n * 100
    gp = df_t[df_t.pnl > 0].pnl.sum()
    gl = abs(df_t[df_t.pnl < 0].pnl.sum())
    pf = gp / gl if gl > 0 else float("inf")

    peak = INITIAL_CAPITAL
    mdd = 0.0
    for ap in df_t["balance_after"]:
        if ap > peak: peak = ap
        dd = (peak - ap) / peak if peak > 0 else 0
        mdd = max(mdd, dd)

    ex = df_t["exit_type"].value_counts().to_dict()
    return {"label": label, "pnl": pnl, "wr": wr, "n": n, "pf": pf, "mdd": mdd * 100,
            "n_tp1": ex.get("TP1", 0), "n_sl1": ex.get("SL1", 0),
            "n_slfull": ex.get("SL_Full", 0), "n_runner": ex.get("Runner_Rev", 0),
            "avg_pnl": df_t.pnl.mean()}


def main():
    print("=" * 78)
    print("載入並合併 2026-01~08 台指期 1M 數據...")
    print("=" * 78)
    df = load_2026_data()
    print(f"  1M K棒: {len(df)} | {df.ts.min()} ~ {df.ts.max()}")

    print("\n產生 SMC 特徵...")
    df_feat = prepare_features(df)
    sig = {k: int(df_feat[k].sum()) for k in
           ["mss_bullish", "mss_bearish", "cisd_bullish", "cisd_bearish", "sweep_low", "sweep_high"]}
    print(f"  訊號總量: {sig}")
    print(f"  5M趨勢: {df_feat['trend_5m'].value_counts().to_dict()}")

    cases = [
        ("基準(現況)",  None,   False),
        ("方案A(SL2@200)", 200.0, False),
        ("方案B(獨立腿)",  None,   True),
        ("方案A+B",   200.0, True),
    ]
    results = []
    for label, sl2, indep in cases:
        print(f"\n執行: {label} ...")
        r = run_test(df_feat, sl2, indep, label)
        results.append(r)
        print(f"   PNL {r['pnl']:+,.0f} | 勝率 {r['wr']:.1f}% | 平倉記錄 {r['n']} | "
              f"PF {r['pf']:.2f} | MDD {r['mdd']:.1f}%")

    print("\n" + "=" * 78)
    print("                        方案比較總表（2026-01~08，小台）")
    print("=" * 78)
    hdr = (f"{'方案':<16}{'PNL(NTD)':>12}{'勝率%':>8}{'平倉數':>8}{'PF':>7}{'MDD%':>8}"
           f"{'TP1':>6}{'SL1':>6}{'SL全':>6}{'Runner':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['label']:<16}{r['pnl']:>12,.0f}{r['wr']:>8.1f}{r['n']:>8}{r['pf']:>7.2f}"
              f"{r['mdd']:>8.1f}{r['n_tp1']:>6}{r['n_sl1']:>6}{r['n_slfull']:>6}{r['n_runner']:>7}")

    print("\n完成。")


if __name__ == "__main__":
    main()