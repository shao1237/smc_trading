# -*- coding: utf-8 -*-
"""
Phase 4 Holdout Audit (2026-07-03 ~ 2026-11-26) & Full 22-Month (2025-02-04 ~ 2026-11-26) Backtest.
Read-only on smc_trader/*, test_*, data/*, and prior data_cache/shioaji_TXFR1_2025-01-01_2026-07-02.csv.
Outputs scratch/holdout_jul_nov_summary.csv.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc_trader.backtester import Backtester
from smc_trader.config import (
    ATR_MA_PERIOD,
    ATR_PERIOD,
    COMMISSION_FEE,
    FUTURES_POINT_VALUE,
    FUTURES_TAX_RATE,
    INITIAL_CAPITAL,
    SLIPPAGE_POINTS,
    SWING_WINDOW_1M,
    SWING_WINDOW_5M,
    VOLUME_MA_PERIOD,
    VOLUME_MULT,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_to_5m
from smc_trader.reporter import Reporter
from smc_trader.smc_detector import SMCDetector

DATA_22M_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-11-26.csv"
STAGE4_CSV = ROOT / "scratch" / "robust_11param_stage4.csv"
OUT_CSV = ROOT / "scratch" / "holdout_jul_nov_summary.csv"

HOLDOUT_START = pd.Timestamp("2026-07-03 00:00:00")
LIVE_START = pd.Timestamp("2026-08-13 00:00:00")
LIVE_END = pd.Timestamp("2026-09-19 23:59:59")
HOLDOUT_MONTHS = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]

SIGNAL_COLS = [
    "sweep_low",
    "sweep_high",
    "mss_bullish",
    "mss_bearish",
    "cisd_bullish",
    "cisd_bearish",
]

_WORKER_DATA: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}
_WORKER_REP: Optional[Reporter] = None


def _init_worker(datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]]) -> None:
    global _WORKER_DATA, _WORKER_REP
    _WORKER_DATA = datasets
    _WORKER_REP = Reporter(output_dir=str(ROOT / "scratch"))


def compute_detector(args: Tuple[pd.DataFrame, float, float]) -> Tuple[Tuple[float, float], pd.DataFrame]:
    df_1m_norm, atr_mult, pb_atr_mult = args
    det = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_period=ATR_PERIOD,
        atr_ma_period=ATR_MA_PERIOD,
        atr_mult=atr_mult,
        pullback_buffer_atr_mult=pb_atr_mult,
    )
    df_5m = resample_to_5m(df_1m_norm)
    df_5m_proc = det.process_5m_structure(df_5m)
    df_1m_proc = det.process_1m_signals(df_1m_norm, df_5m_proc)
    keep_cols = [
        "ts",
        "open",
        "high",
        "low",
        "close",
        "trend_5m",
        "is_volatile",
        "sweep_low",
        "sweep_high",
        "mss_bullish",
        "mss_bearish",
        "cisd_bullish",
        "cisd_bearish",
        "bullish_ob_low",
        "bullish_ob_high",
        "leg_low_1m",
        "confirmed_sl_1m",
        "bearish_ob_high",
        "bearish_ob_low",
        "leg_high_1m",
        "confirmed_sh_1m",
    ]
    return (atr_mult, pb_atr_mult), df_1m_proc[keep_cols].copy()


def _apply_signal_mask(df: pd.DataFrame, signal_filter: str, apply_time_mask: bool) -> pd.DataFrame:
    out = df.copy(deep=False)
    if apply_time_mask:
        t_series = out["ts"].dt.time
        in_win = (t_series >= dt_time(9, 0)) & (t_series <= dt_time(11, 0))
        for col in SIGNAL_COLS:
            out[col] = out[col] & in_win
    if signal_filter == "only_23_star_no_sweep":
        out["sweep_low"] = False
        out["sweep_high"] = False
    elif signal_filter == "only_2_star_mss":
        out["sweep_low"] = False
        out["sweep_high"] = False
        out["cisd_bullish"] = False
        out["cisd_bearish"] = False
    elif signal_filter == "only_3_star_cisd":
        out["sweep_low"] = False
        out["sweep_high"] = False
        out["mss_bullish"] = False
        out["mss_bearish"] = False
    return out


def _metrics_from_trades(trades: List[Dict[str, Any]], start_ts: Any, rep: Reporter) -> Dict[str, Any]:
    if not trades:
        return {
            "total_trades": 0,
            "total_legs": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "net_profit": 0.0,
        }
    bal = INITIAL_CAPITAL
    eq = [{"ts": start_ts, "equity": bal, "balance": bal}]
    for t in trades:
        bal += float(t["pnl"])
        eq.append({"ts": t["exit_time"], "equity": bal, "balance": bal})
    m = rep.calculate_metrics(trades, eq, INITIAL_CAPITAL)
    return {
        "total_trades": int(m["total_trades"]),
        "total_legs": int(m.get("total_legs", m["total_trades"])),
        "win_rate": float(m["win_rate"]),
        "profit_factor": 999.0 if m["profit_factor"] == "Infinity" else float(m["profit_factor"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "net_profit": float(m["net_profit"]),
    }


def _group_parent_exit_time(trades: List[Dict[str, Any]]) -> Dict[int, pd.Timestamp]:
    parent_exit: Dict[int, pd.Timestamp] = {}
    for t in trades:
        pid = int(t.get("position_id", 0))
        xt = pd.Timestamp(t["exit_time"])
        if pid not in parent_exit or xt > parent_exit[pid]:
            parent_exit[pid] = xt
    return parent_exit


def _slice_trades_by_parent_exit(
    trades: List[Dict[str, Any]], start_ts: pd.Timestamp, end_ts: pd.Timestamp
) -> List[Dict[str, Any]]:
    parent_exit = _group_parent_exit_time(trades)
    return [
        t for t in trades
        if start_ts <= parent_exit.get(int(t.get("position_id", 0)), pd.Timestamp(t["exit_time"])) <= end_ts
    ]


def _slice_trades_by_month(trades: List[Dict[str, Any]], ym: str) -> List[Dict[str, Any]]:
    parent_exit = _group_parent_exit_time(trades)
    return [
        t for t in trades
        if parent_exit.get(int(t.get("position_id", 0)), pd.Timestamp(t["exit_time"])).strftime("%Y-%m") == ym
    ]


def run_backtest_mode(
    df_slice: pd.DataFrame,
    cfg: Dict[str, Any],
    eval_mode: str,
    intrabar_path: str,
    rep: Reporter,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if eval_mode == "std_tf":
        df_in = df_slice
        time_filter = True
        min_sig = 1 if cfg["signal_filter"] == "all_123_star" else 2
    elif eval_mode == "masked_tf0":
        df_in = _apply_signal_mask(df_slice, cfg["signal_filter"], apply_time_mask=True)
        time_filter = False
        min_sig = 1
    elif eval_mode == "masked_tf1":
        df_in = _apply_signal_mask(df_slice, cfg["signal_filter"], apply_time_mask=False)
        time_filter = True
        min_sig = 1 if cfg["signal_filter"] == "all_123_star" else 2
    else:
        raise ValueError(f"Unknown eval_mode: {eval_mode}")

    add_on = bool(cfg["add_on_mode"])
    bt = Backtester(
        initial_capital=INITIAL_CAPITAL,
        point_value=FUTURES_POINT_VALUE,
        slippage=SLIPPAGE_POINTS,
        commission=COMMISSION_FEE,
        tax_rate=FUTURES_TAX_RATE,
        default_rr=float(cfg["default_rr"]),
        tp1_rr=float(cfg["tp1_rr"]),
        max_pending_bars=int(cfg["max_pending_bars"]),
        min_sl_points=float(cfg["min_sl_points"]),
        max_sl_points=float(cfg["max_sl_points"]),
        time_filter=time_filter,
        entry_mode=cfg["entry_mode"],
        sl_mode=cfg["sl_mode"],
        tp_mode=cfg["tp_mode"],
        isq_mode=bool(cfg["isq_mode"]),
        add_on_mode=add_on,
        max_position_lots=3 if add_on else 2,
        intrabar_path=intrabar_path,
        min_signal_level=min_sig,
    )
    trades, _ = bt.run(df_in)
    metrics = _metrics_from_trades(trades, df_in["ts"].iloc[0], rep)
    return metrics, trades


def _eval_one(task: Tuple[Dict[str, Any], str]) -> Dict[str, Any]:
    cfg, eval_mode = task
    rep = _WORKER_REP
    ds = _WORKER_DATA[(float(cfg["atr_mult"]), float(cfg["pb_atr_mult"]))]

    row: Dict[str, Any] = {
        "cand_id": cfg["cand_id"],
        "group_type": cfg["group_type"],
        "eval_mode": eval_mode,
        "entry_mode": cfg["entry_mode"],
        "signal_filter": cfg["signal_filter"],
        "sl_mode": cfg["sl_mode"],
        "tp_mode": cfg["tp_mode"],
        "tp1_rr": cfg["tp1_rr"],
        "default_rr": cfg["default_rr"],
        "isq_mode": cfg["isq_mode"],
        "add_on_mode": cfg["add_on_mode"],
        "max_sl_points": cfg["max_sl_points"],
        "max_pending_bars": cfg["max_pending_bars"],
        "atr_mult": cfg["atr_mult"],
        "pb_atr_mult": cfg["pb_atr_mult"],
    }

    for period in ("holdout", "full22m", "pre18m"):
        df_s = ds[period]
        for path in ("ohlc", "reverse_ohlc"):
            m, trades = run_backtest_mode(df_s, cfg, eval_mode, path, rep)
            p = f"{period}_{path}"
            row[f"{p}_pnl"] = m["net_profit"]
            row[f"{p}_trades"] = m["total_trades"]
            row[f"{p}_legs"] = m["total_legs"]
            row[f"{p}_wr"] = m["win_rate"]
            row[f"{p}_pf"] = m["profit_factor"]
            row[f"{p}_mdd"] = m["max_drawdown_pct"]

            if period == "holdout":
                # Monthly parent-position breakdown (2026-07 .. 2026-11)
                for ym in HOLDOUT_MONTHS:
                    ym_key = ym.replace("-", "")
                    m_trades = _slice_trades_by_month(trades, ym)
                    mm = _metrics_from_trades(m_trades, pd.Timestamp(f"{ym}-01"), rep)
                    row[f"m_{ym_key}_{path}_pnl"] = mm["net_profit"]
                    row[f"m_{ym_key}_{path}_trades"] = mm["total_trades"]
                    row[f"m_{ym_key}_{path}_wr"] = mm["win_rate"]
                    row[f"m_{ym_key}_{path}_pf"] = mm["profit_factor"]
                    row[f"m_{ym_key}_{path}_mdd"] = mm["max_drawdown_pct"]

                # Live loss window 2026-08-13 ~ 2026-09-19 from continuous Holdout
                live_trades = _slice_trades_by_parent_exit(trades, LIVE_START, LIVE_END)
                lm = _metrics_from_trades(live_trades, LIVE_START, rep)
                row[f"live0813_0919_{path}_pnl"] = lm["net_profit"]
                row[f"live0813_0919_{path}_trades"] = lm["total_trades"]
                row[f"live0813_0919_{path}_wr"] = lm["win_rate"]
                row[f"live0813_0919_{path}_pf"] = lm["profit_factor"]
                row[f"live0813_0919_{path}_mdd"] = lm["max_drawdown_pct"]

    return row


def build_configs() -> List[Tuple[Dict[str, Any], List[str]]]:
    df_s4 = pd.read_csv(STAGE4_CSV)
    tasks: List[Tuple[Dict[str, Any], List[str]]] = []

    head_default = {
        "cand_id": "HEAD_DEFAULT",
        "group_type": "baseline",
        "entry_mode": "limit",
        "signal_filter": "all_123_star",
        "sl_mode": "single",
        "tp_mode": "two_stage",
        "tp1_rr": 2.0,
        "default_rr": 4.8,
        "isq_mode": True,
        "add_on_mode": True,
        "min_sl_points": 20.0,
        "max_sl_points": 80.0,
        "max_pending_bars": 10,
        "atr_mult": 0.9,
        "pb_atr_mult": 1.0,
    }
    head_no_sweep = dict(head_default)
    head_no_sweep["cand_id"] = "HEAD_NO_SWEEP"
    head_no_sweep["signal_filter"] = "only_23_star_no_sweep"

    tasks.append((head_default, ["std_tf", "masked_tf0"]))
    tasks.append((head_no_sweep, ["std_tf", "masked_tf0"]))

    key_cands = {"CAND_7", "CAND_8", "CAND_9", "CAND_10", "CAND_11", "CAND_12", "CAND_13", "CAND_14", "CAND_15", "CAND_16"}
    for _, r in df_s4.iterrows():
        cid = str(r["cand_id"])
        if cid == "CAND_17":
            continue
        cfg = {
            "cand_id": cid,
            "group_type": "stage4_plateau" if cid in key_cands else "stage4_is_top",
            "entry_mode": str(r["param_entry_mode"]),
            "signal_filter": str(r["param_signal_filter"]),
            "sl_mode": str(r["param_sl_mode"]),
            "tp_mode": str(r["param_tp_mode"]),
            "tp1_rr": float(r["param_tp1_rr"]),
            "default_rr": float(r["param_default_rr"]),
            "isq_mode": bool(r["param_isq_mode"]),
            "add_on_mode": bool(r["param_add_on_mode"]),
            "min_sl_points": float(r["param_min_sl_points"]),
            "max_sl_points": float(r["param_max_sl_points"]),
            "max_pending_bars": int(r["param_max_pending_bars"]),
            "atr_mult": float(r["param_atr_mult"]),
            "pb_atr_mult": float(r["param_pb_atr_mult"]),
        }
        modes = ["std_tf", "masked_tf0", "masked_tf1"] if cid in key_cands else ["std_tf", "masked_tf0"]
        tasks.append((cfg, modes))

        if cid in {"CAND_7", "CAND_8", "CAND_9", "CAND_11", "CAND_12", "CAND_14", "CAND_15", "CAND_16"}:
            cfg_isq = dict(cfg)
            cfg_isq["cand_id"] = f"{cid}_ISQ"
            cfg_isq["group_type"] = "isq_safe"
            cfg_isq["isq_mode"] = True
            tasks.append((cfg_isq, ["std_tf", "masked_tf0", "masked_tf1"]))

    return tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, max(2, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading 22M dataset: {DATA_22M_CSV}")
    df_raw = pd.read_csv(DATA_22M_CSV)
    df_norm = normalize_1m_timestamps(df_raw)
    df_norm["ts"] = pd.to_datetime(df_norm["ts"])
    print(f"22M bars={len(df_norm)}, min={df_norm['ts'].min()}, max={df_norm['ts'].max()}")

    cfg_pairs = build_configs()
    det_keys = sorted({(float(c["atr_mult"]), float(c["pb_atr_mult"])) for c, _ in cfg_pairs})
    print(f"Computing continuous 22M SMCDetector features for {len(det_keys)} detector pairs: {det_keys}")

    datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}
    with ProcessPoolExecutor(max_workers=min(len(det_keys), args.workers)) as ex:
        futs = [ex.submit(compute_detector, (df_norm, k[0], k[1])) for k in det_keys]
        for fut in as_completed(futs):
            key, df_proc = fut.result()
            datasets[key] = {
                "full22m": df_proc,
                "holdout": df_proc[df_proc["ts"] >= HOLDOUT_START].reset_index(drop=True),
                "pre18m": df_proc[df_proc["ts"] < HOLDOUT_START].reset_index(drop=True),
            }
            print(
                f"  detector {key}: full={len(datasets[key]['full22m'])}, "
                f"pre18m={len(datasets[key]['pre18m'])}, holdout={len(datasets[key]['holdout'])}"
            )

    eval_tasks: List[Tuple[Dict[str, Any], str]] = []
    for cfg, modes in cfg_pairs:
        for m in modes:
            eval_tasks.append((cfg, m))

    print(f"Running {len(eval_tasks)} backtest evaluations across {args.workers} workers...")
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(datasets,)
    ) as ex:
        futs = [ex.submit(_eval_one, t) for t in eval_tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    order_map = {t[0]["cand_id"] + "::" + t[1]: idx for idx, t in enumerate(eval_tasks)}
    df_out = pd.DataFrame(rows)
    df_out["_ord"] = (df_out["cand_id"] + "::" + df_out["eval_mode"]).map(order_map)
    df_out = df_out.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    df_out.to_csv(OUT_CSV, index=False)

    print(f"\nSaved {len(df_out)} rows to {OUT_CSV} in {time.perf_counter() - t0:.2f}s")

    print("\n=== [std_tf] LiveMonitor-Consistent Holdout (2026-07-03 ~ 2026-11-26) & Full 22M Summary ===")
    df_std = df_out[df_out["eval_mode"] == "std_tf"]
    for _, r in df_std.iterrows():
        print(
            f"{r['cand_id']:12s} | Holdout OHLC={r['holdout_ohlc_pnl']:9.0f} (rev={r['holdout_reverse_ohlc_pnl']:9.0f}, "
            f"{int(r['holdout_ohlc_trades']):3d}T, WR={r['holdout_ohlc_wr']:5.1f}%, PF={r['holdout_ohlc_pf']:4.2f}, MDD={r['holdout_ohlc_mdd']:5.2f}%) "
            f"| 22M OHLC={r['full22m_ohlc_pnl']:10.0f} (rev={r['full22m_reverse_ohlc_pnl']:10.0f}, "
            f"{int(r['full22m_ohlc_trades']):3d}T, WR={r['full22m_ohlc_wr']:5.1f}%, PF={r['full22m_ohlc_pf']:4.2f}, MDD={r['full22m_ohlc_mdd']:5.2f}%) "
            f"| Live0813-0919={r['live0813_0919_ohlc_pnl']:8.0f} ({int(r['live0813_0919_ohlc_trades']):2d}T)"
        )

    print("\n=== [masked_tf0] robust_11param_scan Mode Key Comparison ===")
    df_m0 = df_out[(df_out["eval_mode"] == "masked_tf0") & (df_out["group_type"].isin(["baseline", "stage4_plateau", "isq_safe"]))]
    for _, r in df_m0.iterrows():
        print(
            f"{r['cand_id']:12s} | Holdout OHLC={r['holdout_ohlc_pnl']:9.0f} (rev={r['holdout_reverse_ohlc_pnl']:9.0f}, "
            f"{int(r['holdout_ohlc_trades']):3d}T, WR={r['holdout_ohlc_wr']:5.1f}%, PF={r['holdout_ohlc_pf']:4.2f}) "
            f"| 22M OHLC={r['full22m_ohlc_pnl']:10.0f} (rev={r['full22m_reverse_ohlc_pnl']:10.0f}, "
            f"{int(r['full22m_ohlc_trades']):3d}T) | Live0813-0919={r['live0813_0919_ohlc_pnl']:8.0f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
