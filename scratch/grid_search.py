import argparse
import itertools
import multiprocessing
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


def prepare_data(max_rows: int = 0):
    cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    df_1m = pd.read_csv(cache_path)
    df_1m["ts"] = pd.to_datetime(df_1m["ts"])
    if max_rows > 0:
        df_1m = df_1m.tail(max_rows).reset_index(drop=True)
    df_1m = normalize_1m_timestamps(df_1m)

    df_is_raw = df_1m[df_1m["ts"] < pd.Timestamp("2026-01-01")].reset_index(drop=True)
    df_oos_raw = df_1m[df_1m["ts"] >= pd.Timestamp("2026-01-01")].reset_index(drop=True)

    det = make_detector()
    df_full = det.process_1m_signals(df_1m, det.process_5m_structure(resample_to_5m(df_1m)))
    df_is = (
        det.process_1m_signals(df_is_raw, det.process_5m_structure(resample_to_5m(df_is_raw)))
        if len(df_is_raw) > 0
        else df_is_raw
    )
    df_oos = (
        det.process_1m_signals(df_oos_raw, det.process_5m_structure(resample_to_5m(df_oos_raw)))
        if len(df_oos_raw) > 0
        else df_oos_raw
    )
    return df_full, df_is, df_oos


def evaluate_slice(df_proc: pd.DataFrame, flags: dict, intrabar_path: str = "ohlc") -> dict:
    if len(df_proc) == 0:
        return {
            "total_trades": 0,
            "total_legs": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "net_profit": 0.0,
        }
    bt = Backtester(**flags, intrabar_path=intrabar_path)
    trades, _ = bt.run(df_proc)
    eq = [{"ts": df_proc["ts"].iloc[0], "equity": bt.initial_capital}]
    for t in trades:
        eq.append({"ts": t["exit_time"], "equity": t["balance_after"]})
    reporter = Reporter(output_dir=os.path.join(PROJECT_ROOT, "reports"))
    return reporter.calculate_metrics(trades, eq, bt.initial_capital)


def worker(task):
    df_full, df_is, df_oos, flags = task
    m_ohlc = evaluate_slice(df_full, flags, "ohlc")
    m_rev = evaluate_slice(df_full, flags, "reverse_ohlc")
    m_is = evaluate_slice(df_is, flags, "ohlc")
    m_oos = evaluate_slice(df_oos, flags, "ohlc")
    m_oos_rev = evaluate_slice(df_oos, flags, "reverse_ohlc")
    return flags, m_ohlc, m_rev, m_is, m_oos, m_oos_rev


def main():
    parser = argparse.ArgumentParser(description="SMC 64-combo matrix grid search (parent-position & dual-path).")
    parser.add_argument("--smoke", action="store_true", help="Run a short tail slice smoke test without overwriting full CSV.")
    args = parser.parse_args()

    max_rows = 8000 if args.smoke else 0
    df_full, df_is, df_oos = prepare_data(max_rows=max_rows)
    print(f"數據載入完成 (full={len(df_full)}, 2025_IS={len(df_is)}, 2026_OOS={len(df_oos)})，產生 64 組網格...")

    conds = {
        "time_filter": [True, False],
        "entry_mode": ["limit", "market"],
        "sl_mode": ["single", "two_stage"],
        "tp_mode": ["single", "two_stage"],
        "isq_mode": [True, False],
        "add_on_mode": [False, True],
    }
    keys = list(conds.keys())
    combinations = list(itertools.product(*(conds[k] for k in keys)))
    tasks = [(df_full, df_is, df_oos, dict(zip(keys, c))) for c in combinations]

    print(f"總共 {len(tasks)} 種組合，開始多核心運算...")
    results = []
    with multiprocessing.Pool(processes=min(len(tasks), multiprocessing.cpu_count())) as pool:
        for r in pool.imap_unordered(worker, tasks):
            results.append(r)
            print(f"完成: {len(results)}/{len(tasks)}", end="\r")

    print("\n運算完成！")
    rows = []
    for flags, m_ohlc, m_rev, m_is, m_oos, m_oos_rev in results:
        rows.append(
            {
                "PNL": m_ohlc["net_profit"],
                "Rev_PNL": m_rev["net_profit"],
                "WinRate%": m_ohlc["win_rate"],
                "Rev_WinRate%": m_rev["win_rate"],
                "Trades": m_ohlc["total_trades"],
                "Legs": m_ohlc.get("total_legs", 0),
                "PF": m_ohlc["profit_factor"],
                "Rev_PF": m_rev["profit_factor"],
                "MDD%": m_ohlc["max_drawdown_pct"],
                "Rev_MDD%": m_rev["max_drawdown_pct"],
                "IS_PNL": m_is["net_profit"],
                "IS_Trades": m_is["total_trades"],
                "IS_PF": m_is["profit_factor"],
                "OOS_PNL": m_oos["net_profit"],
                "OOS_Rev_PNL": m_oos_rev["net_profit"],
                "OOS_Trades": m_oos["total_trades"],
                "OOS_PF": m_oos["profit_factor"],
                "Time": "09-11" if flags["time_filter"] else "All",
                "Entry": flags["entry_mode"],
                "SL": flags["sl_mode"],
                "TP": flags["tp_mode"],
                "ISQ": "Yes" if flags["isq_mode"] else "No",
                "AddOn": "Yes" if flags["add_on_mode"] else "No",
            }
        )

    res_df = pd.DataFrame(rows).sort_values(by="PNL", ascending=False).reset_index(drop=True)
    print("\n================= 最佳 10 組參數 (母倉位 / 含稅 / 雙路徑 / IS-OOS) =================\n")
    print(res_df.head(10).to_string(index=False))
    print("\n================= 最差 10 組參數 =================\n")
    print(res_df.tail(10).to_string(index=False))

    if not args.smoke:
        out_csv = PROJECT_ROOT / "scratch" / "grid_search_results.csv"
        res_df.to_csv(out_csv, index=False)
        print(f"\n完整結果已存檔至 {out_csv}")


if __name__ == "__main__":
    main()
