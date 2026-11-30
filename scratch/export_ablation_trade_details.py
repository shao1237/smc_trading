# -*- coding: utf-8 -*-
"""
Export per-trade (leg-level) backtest details for every (track, cand_id, variant)
from the continuous 22-month backtest (ALL_22M: 2025-02-04 ~ 2026-11-26).

Strict read-only on smc_trader/*, test_*, data/*, and data_cache/*.
Outputs individual CSVs into scratch/trade_details/{track}__{cand_id}__{variant}.csv
plus scratch/trade_details/manifest.csv.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scratch.reverse_exit_ablation import (
    DATA_22M_CSV,
    H1_25_END,
    HOLDOUT_START,
    IS_END,
    MAIN_VARIANTS,
    VARIANTS,
    build_candidates,
    run_cfg,
)
from smc_trader.config import (
    ATR_MA_PERIOD,
    ATR_PERIOD,
    SWING_WINDOW_1M,
    SWING_WINDOW_5M,
    VOLUME_MA_PERIOD,
    VOLUME_MULT,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_to_5m
from smc_trader.reporter import Reporter
from smc_trader.smc_detector import SMCDetector

SUMMARY_CSV = ROOT / "scratch" / "reverse_exit_ablation_summary.csv"
OUT_DIR = ROOT / "scratch" / "trade_details"

EXPORT_COLUMNS = [
    "track",
    "cand_id",
    "variant",
    "position_id",
    "leg_id",
    "qty",
    "entry_time",
    "exit_time",
    "exit_reason",
    "pnl",
    "direction",
    "entry_type",
    "signal_level",
    "entry_price",
    "exit_price",
    "gross_points",
    "net_points",
    "commission_cost",
    "tax_cost",
    "trading_cost",
    "balance_after",
    "rr_achieved",
    "entry_period",
]

_W_DS: Dict[float, pd.DataFrame] = {}
_W_REP: Optional[Reporter] = None


def _init_worker(datasets: Dict[float, pd.DataFrame]) -> None:
    global _W_DS, _W_REP
    _W_DS = datasets
    _W_REP = Reporter(output_dir=str(ROOT / "scratch"))


def _classify_entry_period(ts_val: Any) -> str:
    ts = pd.Timestamp(ts_val)
    if ts < H1_25_END:
        return "H1_2025"
    if ts < IS_END:
        return "H2_2025"
    if ts < HOLDOUT_START:
        return "H1_2026"
    return "HOLDOUT"


def _trades_to_df(track: str, cid: str, var: str, trades: List[Dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=EXPORT_COLUMNS)

    leg_counter: Dict[int, int] = {}
    rows: List[Dict[str, Any]] = []
    for t in trades:
        pid = int(t.get("position_id", 0))
        leg_num = leg_counter.get(pid, 0) + 1
        leg_counter[pid] = leg_num
        rows.append({
            "track": track,
            "cand_id": cid,
            "variant": var,
            "position_id": pid,
            "leg_id": leg_num,
            "qty": int(t["qty"]),
            "entry_time": t["entry_time"],
            "exit_time": t["exit_time"],
            "exit_reason": t["exit_type"],
            "pnl": float(t["pnl"]),
            "direction": t["direction"],
            "entry_type": t.get("entry_type", "UNKNOWN"),
            "signal_level": int(t.get("signal_level", 1)),
            "entry_price": float(t["entry_price"]),
            "exit_price": float(t["exit_price"]),
            "gross_points": float(t["gross_points"]),
            "net_points": float(t["net_points"]),
            "commission_cost": float(t["commission_cost"]),
            "tax_cost": float(t["tax_cost"]),
            "trading_cost": float(t["trading_cost"]),
            "balance_after": float(t["balance_after"]),
            "rr_achieved": float(t["rr_achieved"]),
            "entry_period": _classify_entry_period(t["entry_time"]),
        })
    return pd.DataFrame(rows, columns=EXPORT_COLUMNS)


def _export_task(task: Tuple[str, Dict[str, Any], pd.DataFrame]) -> List[Dict[str, Any]]:
    track, cfg, sum_ref = task
    cid = cfg["cand_id"]
    df_22m = _W_DS[cfg["pb_atr_mult"]]
    rep = _W_REP
    var_list = VARIANTS if track == "csv_standard" else MAIN_VARIANTS

    manifest_rows: List[Dict[str, Any]] = []
    for var in var_list:
        metrics, trades, _ = run_cfg(df_22m, cfg, track, var, rep, intrabar_path="ohlc", record_reverse_events=False)
        df_out = _trades_to_df(track, cid, var, trades)

        # Cross-check against reverse_exit_ablation_summary.csv if present
        ref_match = sum_ref[(sum_ref["track"] == track) & (sum_ref["cand_id"] == cid) & (sum_ref["variant"] == var)]
        if not ref_match.empty:
            rr = ref_match.iloc[0]
            assert abs(float(df_out["pnl"].sum()) - float(rr["ALL22_pnl"])) < 1e-3, (
                track, cid, var, float(df_out["pnl"].sum()), float(rr["ALL22_pnl"])
            )
            n_parents = int(df_out["position_id"].nunique()) if not df_out.empty else 0
            assert n_parents == int(rr["ALL22_trades"]), (track, cid, var, n_parents, int(rr["ALL22_trades"]))

        fname = f"{track}__{cid}__{var}.csv"
        fpath = OUT_DIR / fname
        df_out.to_csv(fpath, index=False, encoding="utf-8-sig")

        manifest_rows.append({
            "filename": fname,
            "track": track,
            "cand_id": cid,
            "variant": var,
            "parent_trades": int(df_out["position_id"].nunique()) if not df_out.empty else 0,
            "legs": int(len(df_out)),
            "total_lots_exited": int(df_out["qty"].sum()) if not df_out.empty else 0,
            "total_pnl": round(float(df_out["pnl"].sum()), 2) if not df_out.empty else 0.0,
            "win_rate_pct": float(metrics["win_rate"]),
            "profit_factor": float(metrics["profit_factor"]) if metrics["profit_factor"] != "Infinity" else 999.0,
            "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
        })
    print(f"  [EXPORTED] {track} / {cid} ({len(var_list)} files)", flush=True)
    return manifest_rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATA_22M_CSV.name} ...")
    df_raw = pd.read_csv(DATA_22M_CSV, parse_dates=["ts"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df_norm = normalize_1m_timestamps(df_raw)
    df_5m_base = resample_to_5m(df_norm)

    datasets: Dict[float, pd.DataFrame] = {}
    for pb in (1.0, 1.4):
        det = SMCDetector(
            swing_window_5m=SWING_WINDOW_5M,
            swing_window_1m=SWING_WINDOW_1M,
            volume_ma_period=VOLUME_MA_PERIOD,
            volume_mult=VOLUME_MULT,
            atr_period=ATR_PERIOD,
            atr_ma_period=ATR_MA_PERIOD,
            atr_mult=0.9,
            pullback_buffer_atr_mult=pb,
        )
        df_5m_proc = det.process_5m_structure(df_5m_base)
        datasets[pb] = det.process_1m_signals(df_norm, df_5m_proc)

    cands = build_candidates()
    sum_ref = pd.read_csv(SUMMARY_CSV) if SUMMARY_CSV.exists() else pd.DataFrame()
    tasks = [(track, cfg, sum_ref) for track in ("csv_standard", "raw_standard") for cfg in cands]

    n_workers = min(len(tasks), max(4, (os.cpu_count() or 8) - 2))
    print(f"Exporting per-trade CSVs across {n_workers} workers into {OUT_DIR} ...")

    manifest: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(datasets,)) as pool:
        futs = [pool.submit(_export_task, tk) for tk in tasks]
        for fut in as_completed(futs):
            manifest.extend(fut.result())

    cand_order = {c["cand_id"]: i for i, c in enumerate(cands)}
    var_order = {v: i for i, v in enumerate(VARIANTS)}
    manifest.sort(key=lambda r: (0 if r["track"] == "csv_standard" else 1, cand_order[r["cand_id"]], var_order[r["variant"]]))

    df_man = pd.DataFrame(manifest)
    df_man.to_csv(OUT_DIR / "manifest.csv", index=False, encoding="utf-8-sig")

    print(f"\n[DONE] Exported {len(df_man)} trade detail CSV files (+ manifest.csv) in {time.time() - t0:.2f}s.")
    print(df_man[["filename", "parent_trades", "legs", "total_pnl", "win_rate_pct", "profit_factor", "max_drawdown_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
