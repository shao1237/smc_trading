import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from smc_trader.backtester import Backtester
from smc_trader.config import (
    ATR_MA_PERIOD,
    ATR_PERIOD,
    DATA_CACHE_DIR,
    INITIAL_CAPITAL,
    SWING_WINDOW_1M,
    SWING_WINDOW_5M,
    VOLUME_MA_PERIOD,
    VOLUME_MULT,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_to_5m
from smc_trader.reporter import Reporter
from smc_trader.smc_detector import SMCDetector


def main():
    parser = argparse.ArgumentParser(description="Optimize ATR volatility threshold with parent-position metrics.")
    parser.add_argument("--data", type=str, default="shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on tail slice.")
    args = parser.parse_args()

    cache_file = Path(DATA_CACHE_DIR) / args.data
    if not cache_file.exists():
        print(f"找不到快取數據: {cache_file}")
        sys.exit(1)

    df_1m = pd.read_csv(cache_file)
    df_1m["ts"] = pd.to_datetime(df_1m["ts"])
    if args.smoke:
        df_1m = df_1m.tail(8000).reset_index(drop=True)
    df_1m = normalize_1m_timestamps(df_1m)
    df_5m = resample_to_5m(df_1m)

    atr_candidates = [0.7, 0.9, 1.1] if args.smoke else np.arange(0.5, 1.6, 0.05)
    reporter = Reporter(output_dir=os.path.join(PROJECT_ROOT, "reports"))
    results = []

    print(f"開始進行 ATR 波動率門檻掃描 ({args.data}, {len(df_1m)} 根 1M K 線)...")
    print("=" * 98)
    print(f"{'ATR Mult':<10} | {'母倉位':<6} | {'平倉腿':<6} | {'母勝率%':<8} | {'母PF':<6} | {'MDD%':<7} | {'OHLC淨利':<13} | {'Rev淨利':<13}")
    print("-" * 98)

    # Process 5M and 1M features once; atr_mult only governs the is_volatile mask
    base_det = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_period=ATR_PERIOD,
        atr_ma_period=ATR_MA_PERIOD,
        atr_mult=0.9,
    )
    df_5m_proc = base_det.process_5m_structure(df_5m)
    df_1m_base = base_det.process_1m_signals(df_1m, df_5m_proc)
    has_atr = df_1m_base["atr"].notna() & df_1m_base["atr_ma"].notna()

    for am in atr_candidates:
        am_val = round(float(am), 2)
        df_1m_proc = df_1m_base.copy()
        df_1m_proc["is_volatile"] = True
        df_1m_proc.loc[has_atr, "is_volatile"] = df_1m_proc.loc[has_atr, "atr"] >= (df_1m_proc.loc[has_atr, "atr_ma"] * am_val)

        bt = Backtester()
        trades, _ = bt.run(df_1m_proc)
        eq = [{"ts": df_1m_proc["ts"].iloc[0], "equity": INITIAL_CAPITAL}] + [
            {"ts": t["exit_time"], "equity": t["balance_after"]} for t in trades
        ]
        m = reporter.calculate_metrics(trades, eq, INITIAL_CAPITAL)

        bt_rev = Backtester(intrabar_path="reverse_ohlc")
        bt_rev.run(df_1m_proc)
        rev_pnl = round(float(bt_rev.balance - bt_rev.initial_capital), 1)

        results.append(
            {
                "atr_mult": am_val,
                "trades": m["total_trades"],
                "legs": m.get("total_legs", 0),
                "win_rate": m["win_rate"],
                "profit_factor": m["profit_factor"],
                "mdd": m["max_drawdown_pct"],
                "net_profit": m["net_profit"],
                "rev_net_profit": rev_pnl,
            }
        )
        print(
            f"{am_val:<10.2f} | {m['total_trades']:<6} | {m.get('total_legs', 0):<6} | {m['win_rate']:<8.2f} | "
            f"{str(m['profit_factor']):<6} | {m['max_drawdown_pct']:<7.2f} | {m['net_profit']:+11,.0f} | {rev_pnl:+11,.0f}"
        )

    print("=" * 98)
    best_res = max(results, key=lambda x: (x["net_profit"], -x["mdd"]))
    print(f"樣本內淨損益最優 ATR 倍數: {best_res['atr_mult']:.2f}")
    print(
        f"  母倉位: {best_res['trades']} 筆 ({best_res['legs']} 腿) | 勝率: {best_res['win_rate']:.2f}% | "
        f"PF: {best_res['profit_factor']} | MDD: {best_res['mdd']:.2f}% | "
        f"OHLC淨利: {best_res['net_profit']:+,.0f} NTD | Rev淨利: {best_res['rev_net_profit']:+,.0f} NTD"
    )


if __name__ == "__main__":
    main()
