import argparse
import itertools
import multiprocessing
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
from smc_trader.stats_validator import StatsValidator


def make_detector() -> SMCDetector:
    return SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_period=ATR_PERIOD,
        atr_ma_period=ATR_MA_PERIOD,
        atr_mult=ATR_MULT,
    )


def prepare_raw_and_full(max_rows: int = 0):
    cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    print(f"載入資料: {cache_path}")
    df_1m = pd.read_csv(cache_path)
    df_1m["ts"] = pd.to_datetime(df_1m["ts"])
    if max_rows > 0:
        df_1m = df_1m.tail(max_rows).reset_index(drop=True)
    df_1m = normalize_1m_timestamps(df_1m)

    det = make_detector()
    df_5m = resample_to_5m(df_1m)
    df_1m_proc = det.process_1m_signals(df_1m, det.process_5m_structure(df_5m))
    return df_1m, df_1m_proc


def worker(task):
    df_proc, flags = task
    bt = Backtester(**flags)
    trades, _ = bt.run(df_proc)
    bt_rev = Backtester(**flags, intrabar_path="reverse_ohlc")
    bt_rev.run(df_proc)
    return flags, trades, round(float(bt_rev.balance - bt_rev.initial_capital), 1)


def group_parent_pnls(trades):
    groups = StatsValidator._group_trades_by_position(trades)
    return np.array([sum(t["pnl"] for t in grp) for grp in groups], dtype=float)


def calculate_mdd(pnls: np.ndarray, initial_capital: float = INITIAL_CAPITAL) -> float:
    peak = initial_capital
    mdd = 0.0
    equity = initial_capital
    for pnl in pnls:
        equity += pnl
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0 else 0.0
        if dd > mdd:
            mdd = dd
    return mdd


def run_mcpt_mdd(parent_pnls: np.ndarray, n_permutations: int = 2000) -> float:
    if len(parent_pnls) < 2:
        return 1.0
    actual_mdd = calculate_mdd(parent_pnls)
    rng = np.random.default_rng(42)
    worse_or_equal = 0
    for _ in range(n_permutations):
        perm = rng.permutation(parent_pnls)
        if calculate_mdd(perm) >= actual_mdd:
            worse_or_equal += 1
    return 1.0 - (worse_or_equal / n_permutations)


def run_block_bootstrap(parent_pnls: np.ndarray, block_size: int = 10, n_bootstraps: int = 5000):
    n = len(parent_pnls)
    if n == 0:
        return 0.0, 0.0
    eff_block = min(block_size, n)
    rng = np.random.default_rng(42)
    num_blocks = n // eff_block + 1
    bootstrap_pnls = np.empty(n_bootstraps, dtype=float)
    for b in range(n_bootstraps):
        starts = rng.integers(0, n - eff_block + 1, size=num_blocks)
        sample = np.concatenate([parent_pnls[s : s + eff_block] for s in starts])[:n]
        bootstrap_pnls[b] = np.sum(sample)
    return float(np.percentile(bootstrap_pnls, 2.5)), float(np.percentile(bootstrap_pnls, 97.5))


def wfa_fold_worker(task):
    fold_idx, is_rng, os_rng, df_is_raw, df_os_raw, combo_list = task
    det = make_detector()
    df_is_proc = det.process_1m_signals(df_is_raw, det.process_5m_structure(resample_to_5m(df_is_raw)))
    df_os_proc = det.process_1m_signals(df_os_raw, det.process_5m_structure(resample_to_5m(df_os_raw)))

    best_is_pnl = -float("inf")
    best_flags = combo_list[0]
    for flags in combo_list:
        bt_is = Backtester(**flags)
        bt_is.run(df_is_proc)
        pnl_is = bt_is.balance - bt_is.initial_capital
        if pnl_is > best_is_pnl:
            best_is_pnl = pnl_is
            best_flags = flags

    bt_os = Backtester(**best_flags)
    tr_os, _ = bt_os.run(df_os_proc)
    os_pnl = bt_os.balance - bt_os.initial_capital

    bt_os_rev = Backtester(**best_flags, intrabar_path="reverse_ohlc")
    bt_os_rev.run(df_os_proc)
    os_rev_pnl = bt_os_rev.balance - bt_os_rev.initial_capital
    return fold_idx, is_rng, os_rng, best_flags, best_is_pnl, os_pnl, os_rev_pnl, len(StatsValidator._group_trades_by_position(tr_os))


def main():
    parser = argparse.ArgumentParser(description="SMC 64-combo statistical validation (parent-position & non-leaking WFA).")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on tail slice.")
    args = parser.parse_args()

    df_raw, df_proc = prepare_raw_and_full(max_rows=15000 if args.smoke else 0)

    conds = {
        "time_filter": [True, False],
        "entry_mode": ["limit", "market"],
        "sl_mode": ["single", "two_stage"],
        "tp_mode": ["single", "two_stage"],
        "isq_mode": [True, False],
        "add_on_mode": [False, True],
    }
    keys = list(conds.keys())
    combo_list = [dict(zip(keys, c)) for c in itertools.product(*(conds[k] for k in keys))]
    tasks = [(df_proc, flags) for flags in combo_list]

    print(f"啟動 {len(tasks)} 組回測...")
    results = []
    with multiprocessing.Pool(processes=min(len(tasks), multiprocessing.cpu_count())) as pool:
        for r in pool.imap_unordered(worker, tasks):
            results.append(r)
            print(f"完成: {len(results)}/{len(tasks)}", end="\r")
    print("\n回測完畢，開始母倉位統計驗證...\n")

    unique_trade_seqs = set()
    total_pnls = []
    reporter = Reporter(output_dir=os.path.join(PROJECT_ROOT, "reports"))
    for flags, trades, rev_pnl in results:
        parent_pnls = group_parent_pnls(trades)
        seq = tuple(round(float(p), 2) for p in parent_pnls)
        unique_trade_seqs.add(seq)
        eq = [{"ts": df_proc["ts"].iloc[0], "equity": INITIAL_CAPITAL}] + [
            {"ts": t["exit_time"], "equity": t["balance_after"]} for t in trades
        ]
        m = reporter.calculate_metrics(trades, eq, INITIAL_CAPITAL)
        total_pnls.append((m["net_profit"], rev_pnl, flags, trades, parent_pnls, m))

    n_eff = max(1, len(unique_trade_seqs))
    bonferroni_p = 0.05 / n_eff
    print("【Bonferroni 校正】")
    print(f"名目策略數: {len(combo_list)}")
    print(f"實質獨立母倉位策略數 (N_eff): {n_eff}")
    print(f"修正後顯著水準: {bonferroni_p:.4f}\n")

    total_pnls.sort(key=lambda x: x[0], reverse=True)
    validator = StatsValidator()

    print("================= 最佳 10 組參數之母倉位統計驗證 =================")
    n_perm = 200 if args.smoke else 2000
    n_boot = 500 if args.smoke else 5000
    for rank in range(min(10, len(total_pnls))):
        best_pnl, rev_pnl, best_flags, best_trades, parent_pnls, m = total_pnls[rank]
        print(f"\n【Top {rank+1} 策略表現】")
        print(f"參數: {best_flags}")
        print(
            f"OHLC 淨利: {best_pnl:+,.0f} NTD | reverse_ohlc 淨利: {rev_pnl:+,.0f} NTD | "
            f"母倉位: {m['total_trades']} 筆 ({m.get('total_legs', 0)} 腿) | 勝率: {m['win_rate']}% | PF: {m['profit_factor']} | MDD: {m['max_drawdown_pct']}%"
        )

        ci_lower, ci_upper = run_block_bootstrap(parent_pnls, block_size=10, n_bootstraps=n_boot)
        print(f"  [母倉位 Block Bootstrap N={n_boot}, block=10] 95% CI: [{ci_lower:+,.0f}, {ci_upper:+,.0f}] NTD -> {'通過' if ci_lower > 0 else '未通過'}")

        mcpt_dir = validator.run_mcpt(best_trades, num_permutations=n_perm)
        mcpt_mdd_p = run_mcpt_mdd(parent_pnls, n_permutations=n_perm)
        print(
            f"  [母倉位 MCPT] 方向排列 p={mcpt_dir['p_value']:.4f} ({'通過' if mcpt_dir['p_value'] < bonferroni_p else '未通過'}) | "
            f"MDD 順序排列 p={mcpt_mdd_p:.4f} ({'通過' if mcpt_mdd_p < bonferroni_p else '未通過'})"
        )

    print("\n【WFA 獨立滾動前向分析 (無跨摺狀態洩漏)】")
    min_date = df_raw["ts"].min()
    max_date = df_raw["ts"].max()
    fold_tasks = []
    if args.smoke:
        total_span = len(df_raw)
        step = total_span // 4
        for idx in range(2):
            is_slice = df_raw.iloc[idx * step : idx * step + step * 2].reset_index(drop=True)
            os_slice = df_raw.iloc[idx * step + step * 2 : idx * step + step * 3].reset_index(drop=True)
            if len(is_slice) > 100 and len(os_slice) > 50:
                is_rng = f"{is_slice['ts'].min().strftime('%Y-%m-%d')}~{is_slice['ts'].max().strftime('%m-%d')}"
                os_rng = f"{os_slice['ts'].min().strftime('%Y-%m-%d')}~{os_slice['ts'].max().strftime('%m-%d')}"
                fold_tasks.append((idx + 1, is_rng, os_rng, is_slice, os_slice, combo_list))
    else:
        for i in range(14):
            is_start = min_date + pd.DateOffset(months=i)
            is_end = is_start + pd.DateOffset(months=3)
            os_start = is_end
            os_end = os_start + pd.DateOffset(months=1)
            if os_start >= max_date:
                break
            is_slice = df_raw[(df_raw["ts"] >= is_start) & (df_raw["ts"] < is_end)].reset_index(drop=True)
            os_slice = df_raw[(df_raw["ts"] >= os_start) & (df_raw["ts"] < os_end)].reset_index(drop=True)
            if len(is_slice) > 100 and len(os_slice) > 50:
                is_rng = f"{is_slice['ts'].min().strftime('%Y-%m-%d')}~{is_slice['ts'].max().strftime('%m-%d')}"
                os_rng = f"{os_slice['ts'].min().strftime('%Y-%m-%d')}~{os_slice['ts'].max().strftime('%m-%d')}"
                fold_tasks.append((i + 1, is_rng, os_rng, is_slice, os_slice, combo_list))

    wfa_results = []
    if fold_tasks:
        with multiprocessing.Pool(processes=min(len(fold_tasks), multiprocessing.cpu_count())) as pool:
            wfa_results = pool.map(wfa_fold_worker, fold_tasks)

    print("Fold | IS Window              | OS Window              | IS PNL      | OS PNL      | OS Rev PNL  | OS Trades | 最優參數")
    print("-" * 120)
    wfa_os_pnls = []
    wfa_os_rev_pnls = []
    for fold_idx, is_rng, os_rng, best_flags, is_pnl, os_pnl, os_rev_pnl, os_trades in sorted(wfa_results, key=lambda x: x[0]):
        wfa_os_pnls.append(os_pnl)
        wfa_os_rev_pnls.append(os_rev_pnl)
        print(f" {fold_idx:02d}  | {is_rng:<22} | {os_rng:<22} | {is_pnl:>+10,.0f} | {os_pnl:>+10,.0f} | {os_rev_pnl:>+10,.0f} | {os_trades:>9} | {best_flags}")

    if wfa_os_pnls:
        win_folds = sum(1 for p in wfa_os_pnls if p > 0)
        print("-" * 120)
        print(f"WFA 樣本外總獲利 (ohlc): {sum(wfa_os_pnls):+,.0f} NTD | (reverse_ohlc): {sum(wfa_os_rev_pnls):+,.0f} NTD")
        print(f"WFA 摺數勝率: {win_folds}/{len(wfa_os_pnls)} ({(win_folds / len(wfa_os_pnls)) * 100:.1f}%)")


if __name__ == "__main__":
    main()
