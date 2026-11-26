import argparse
import os
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from smc_trader.backtester import Backtester
from smc_trader.config import (
    ATR_MA_PERIOD,
    ATR_MULT,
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


STAR_ORDER = ["★ Sweep (流動性掠奪)", "★★ MSS (結構轉換)", "★★★ CISD (交付改變)"]


def map_signal_star(entry_type: str, signal_level: int = 1) -> str:
    et = str(entry_type).lower()
    if "cisd" in et or signal_level == 3:
        return "★★★ CISD (交付改變)"
    if "mss" in et or signal_level == 2:
        return "★★ MSS (結構轉換)"
    if "sweep" in et or signal_level == 1:
        return "★ Sweep (流動性掠奪)"
    return "未知訊號"


def summarize_subset(pnls: pd.Series):
    cnt = len(pnls)
    if cnt == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    wr = (len(wins) / cnt) * 100.0
    avg_gain = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = abs(float(losses.mean())) if len(losses) > 0 else 0.0
    real_rr = avg_gain / avg_loss if avg_loss > 0 else (float("inf") if avg_gain > 0 else 0.0)
    tot_gain = float(wins.sum()) if len(wins) > 0 else 0.0
    tot_loss = abs(float(losses.sum())) if len(losses) > 0 else 0.0
    pf = tot_gain / tot_loss if tot_loss > 0 else (99.9 if tot_gain > 0 else 0.0)
    return cnt, wr, real_rr, pf, float(pnls.sum())


def build_parent_df(df_trades: pd.DataFrame) -> pd.DataFrame:
    if df_trades.empty:
        return df_trades
    grouped = (
        df_trades.groupby("position_id", sort=False)
        .agg(
            direction=("direction", "first"),
            entry_type=("entry_type", "first"),
            signal_level=("signal_level", "first"),
            pnl=("pnl", "sum"),
        )
        .reset_index()
    )
    grouped["star"] = [map_signal_star(et, sl) for et, sl in zip(grouped["entry_type"], grouped["signal_level"])]
    return grouped


def print_breakdown(df_trades: pd.DataFrame, title_suffix: str):
    if df_trades.empty:
        print(f"[{title_suffix}] 回測期間內無成交記錄。")
        return

    df_legs = df_trades.copy()
    df_legs["star"] = [map_signal_star(et, sl) for et, sl in zip(df_legs["entry_type"], df_legs["signal_level"])]
    df_pos = build_parent_df(df_trades)

    print("\n" + "=" * 100)
    print(f"  【SMC 訊號階層 ★ vs ★★ vs ★★★ 拆解 ({title_suffix})】")
    print("=" * 100)
    print(f"{'訊號類型':<24} | {'母倉位':<6} | {'母勝率%':<8} | {'母PF':<6} | {'平倉腿':<6} | {'腿勝率%':<8} | {'淨損益 (NTD)':<14}")
    print("-" * 100)
    for star in STAR_ORDER:
        p_sub = df_pos[df_pos["star"] == star]["pnl"]
        l_sub = df_legs[df_legs["star"] == star]["pnl"]
        pc, pwr, _, ppf, ppnl = summarize_subset(p_sub)
        lc, lwr, _, _, _ = summarize_subset(l_sub)
        print(f"{star:<24} | {pc:<6} | {pwr:<8.2f} | {ppf:<6.2f} | {lc:<6} | {lwr:<8.2f} | {ppnl:+,.0f} NTD")

    print("\n" + "=" * 100)
    print(f"  【多空方向 LONG vs SHORT 拆解 ({title_suffix})】")
    print("=" * 100)
    print(f"{'交易方向':<24} | {'母倉位':<6} | {'母勝率%':<8} | {'母PF':<6} | {'平倉腿':<6} | {'腿勝率%':<8} | {'淨損益 (NTD)':<14}")
    print("-" * 100)
    for d in ["LONG", "SHORT"]:
        d_name = "多單 (LONG)" if d == "LONG" else "空單 (SHORT)"
        p_sub = df_pos[df_pos["direction"] == d]["pnl"]
        l_sub = df_legs[df_legs["direction"] == d]["pnl"]
        pc, pwr, _, ppf, ppnl = summarize_subset(p_sub)
        lc, lwr, _, _, _ = summarize_subset(l_sub)
        print(f"{d_name:<24} | {pc:<6} | {pwr:<8.2f} | {ppf:<6.2f} | {lc:<6} | {lwr:<8.2f} | {ppnl:+,.0f} NTD")

    print("\n" + "=" * 100)
    print(f"  【交叉矩陣：多空方向 x 訊號星級 ({title_suffix})】")
    print("=" * 100)
    print(f"{'細分組合':<30} | {'母倉位':<6} | {'母勝率%':<8} | {'母PF':<6} | {'平倉腿':<6} | {'淨損益 (NTD)':<14}")
    print("-" * 100)
    for d in ["LONG", "SHORT"]:
        for star in STAR_ORDER:
            d_label = "多單" if d == "LONG" else "空單"
            label = f"{d_label} + {star}"
            p_sub = df_pos[(df_pos["direction"] == d) & (df_pos["star"] == star)]["pnl"]
            l_sub = df_legs[(df_legs["direction"] == d) & (df_legs["star"] == star)]["pnl"]
            pc, pwr, _, ppf, ppnl = summarize_subset(p_sub)
            lc = len(l_sub)
            print(f"{label:<30} | {pc:<6} | {pwr:<8.2f} | {ppf:<6.2f} | {lc:<6} | {ppnl:+,.0f} NTD")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="SMC Signal Star-Level Breakdown Analysis (18m default).")
    parser.add_argument("--data", type=str, default="shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test on tail 8000 bars.")
    args = parser.parse_args()

    cache_path = os.path.join(DATA_CACHE_DIR, args.data)
    df_1m = pd.read_csv(cache_path)
    df_1m["ts"] = pd.to_datetime(df_1m["ts"])
    if args.smoke:
        df_1m = df_1m.tail(8000).reset_index(drop=True)
    df_1m = normalize_1m_timestamps(df_1m)
    print(f"數據載入成功 ({args.data}): 共 {len(df_1m)} 根 1M K 線 ({df_1m['ts'].min()} ~ {df_1m['ts'].max()})")

    df_5m = resample_to_5m(df_1m)
    detector = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_period=ATR_PERIOD,
        atr_ma_period=ATR_MA_PERIOD,
        atr_mult=ATR_MULT,
    )
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)

    reporter = Reporter(output_dir=os.path.join(PROJECT_ROOT, "reports"))

    for label, min_lvl in [("預設全星級 (1★+2★+3★)", 1), ("過濾 1★ Sweep (僅 2★ MSS + 3★ CISD)", 2)]:
        bt = Backtester(min_signal_level=min_lvl)
        trades, _ = bt.run(df_1m_proc)
        eq = [{"ts": df_1m_proc["ts"].iloc[0], "equity": INITIAL_CAPITAL}] + [
            {"ts": t["exit_time"], "equity": t["balance_after"]} for t in trades
        ]
        m = reporter.calculate_metrics(trades, eq, INITIAL_CAPITAL)
        bt_rev = Backtester(min_signal_level=min_lvl, intrabar_path="reverse_ohlc")
        bt_rev.run(df_1m_proc)
        rev_pnl = bt_rev.balance - bt_rev.initial_capital
        print(
            f"\n[{label}] 母倉位: {m['total_trades']} 筆 ({m.get('total_legs', 0)} 腿) | 勝率: {m['win_rate']}% | "
            f"PF: {m['profit_factor']} | MDD: {m['max_drawdown_pct']}% | OHLC淨利: {m['net_profit']:+,.0f} | reverse_ohlc淨利: {rev_pnl:+,.0f}"
        )
        print_breakdown(pd.DataFrame(trades), label)


if __name__ == "__main__":
    main()
