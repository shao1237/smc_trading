# -*- coding: utf-8 -*-
"""
11 維度 SMC 策略參數與訊號交叉尋優 + 六道防運氣 (Anti-Luck) 嚴格驗證掃描器。
嚴格唯讀 smc_trader/* 與歷史 data_cache/*.csv，僅輸出 scratch/robust_11param_results.csv。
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
from smc_trader.stats_validator import StatsValidator

DATA_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-07-02.csv"
OUT_CSV = ROOT / "scratch" / "robust_11param_results.csv"
STAGE4_CSV = ROOT / "scratch" / "robust_11param_stage4.csv"

IS_CUTOFF = pd.Timestamp("2026-01-01 00:00:00")

TIME_WINDOWS: Dict[str, Optional[Tuple[dt_time, dt_time]]] = {
    "09:00-11:00": (dt_time(9, 0), dt_time(11, 0)),
    "08:45-12:00": (dt_time(8, 45), dt_time(12, 0)),
    "08:45-13:15": (dt_time(8, 45), dt_time(13, 15)),
    "Day_08:45-13:30": (dt_time(8, 45), dt_time(13, 30)),
    "All": None,
}

SIGNAL_FILTERS = [
    "all_123_star",
    "only_23_star_no_sweep",
    "only_2_star_mss",
    "only_3_star_cisd",
]

SIGNAL_COLS = [
    "sweep_low",
    "sweep_high",
    "mss_bullish",
    "mss_bearish",
    "cisd_bullish",
    "cisd_bearish",
]

# Worker-local state initialized once per worker process
_WORKER_DATASETS: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}
_WORKER_REPORTER = Reporter(output_dir=str(ROOT / "scratch"))


def _init_worker(datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]]) -> None:
    global _WORKER_DATASETS
    _WORKER_DATASETS = datasets


def compute_detector_df(args: Tuple[pd.DataFrame, float, float]) -> Tuple[Tuple[float, float], pd.DataFrame]:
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


def apply_signal_and_time_mask(df: pd.DataFrame, time_window: str, signal_filter: str) -> pd.DataFrame:
    out = df.copy(deep=False)
    win = TIME_WINDOWS[time_window]
    if win is not None:
        t_series = out["ts"].dt.time
        in_win = (t_series >= win[0]) & (t_series <= win[1])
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
    elif signal_filter != "all_123_star":
        raise ValueError(f"Unknown signal_filter: {signal_filter}")
    return out


def run_single_backtest(
    df_slice: pd.DataFrame,
    cfg: Dict[str, Any],
    intrabar_path: str,
    reporter: Optional[Reporter] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if df_slice.empty:
        return {
            "total_trades": 0,
            "total_legs": 0,
            "win_rate": 0.0,
            "avg_rr": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "net_profit": 0.0,
        }, []

    df_masked = apply_signal_and_time_mask(df_slice, cfg["time_window"], cfg["signal_filter"])
    add_on_mode = bool(cfg["add_on_mode"])
    max_lots = 3 if add_on_mode else 2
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
        time_filter=False,
        entry_mode=cfg["entry_mode"],
        sl_mode=cfg["sl_mode"],
        tp_mode=cfg["tp_mode"],
        isq_mode=bool(cfg["isq_mode"]),
        add_on_mode=add_on_mode,
        max_position_lots=max_lots,
        intrabar_path=intrabar_path,
    )
    trades, _ = bt.run(df_masked)
    eq = [{"ts": df_masked["ts"].iloc[0], "equity": INITIAL_CAPITAL, "balance": INITIAL_CAPITAL}]
    for t in trades:
        eq.append({"ts": t["exit_time"], "equity": t["balance_after"], "balance": t["balance_after"]})
    rep = reporter or _WORKER_REPORTER
    metrics = rep.calculate_metrics(trades, eq, INITIAL_CAPITAL)
    return metrics, trades


def _eval_task(task: Tuple[Dict[str, Any], Tuple[str, ...]]) -> Dict[str, Any]:
    cfg, eval_modes = task
    det_key = (float(cfg["atr_mult"]), float(cfg["pb_atr_mult"]))
    ds = _WORKER_DATASETS[det_key]
    res: Dict[str, Any] = dict(cfg)

    for mode in eval_modes:
        split, path = mode.split(":")
        df_slice = ds[split]
        m, _ = run_single_backtest(df_slice, cfg, path)
        prefix = f"{split}_{path}"
        res[f"{prefix}_pnl"] = float(m["net_profit"])
        res[f"{prefix}_trades"] = int(m["total_trades"])
        res[f"{prefix}_legs"] = int(m.get("total_legs", m["total_trades"]))
        res[f"{prefix}_wr"] = float(m["win_rate"])
        pf = m["profit_factor"]
        res[f"{prefix}_pf"] = 999.0 if pf == "Infinity" else float(pf)
        res[f"{prefix}_mdd"] = float(m["max_drawdown_pct"])
    return res


def cfg_key(cfg: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        cfg["entry_mode"],
        cfg["time_window"],
        cfg["signal_filter"],
        cfg["sl_mode"],
        cfg["tp_mode"],
        float(cfg["tp1_rr"]),
        float(cfg["default_rr"]),
        bool(cfg["isq_mode"]),
        bool(cfg["add_on_mode"]),
        float(cfg["min_sl_points"]),
        float(cfg["max_sl_points"]),
        int(cfg["max_pending_bars"]),
        float(cfg["atr_mult"]),
        float(cfg["pb_atr_mult"]),
    )


def make_cfg(
    entry_mode: str = "limit",
    time_window: str = "09:00-11:00",
    signal_filter: str = "all_123_star",
    sl_mode: str = "single",
    tp_mode: str = "two_stage",
    tp1_rr: float = 2.0,
    default_rr: float = 4.8,
    isq_mode: bool = True,
    add_on_mode: bool = True,
    min_sl_points: float = 20.0,
    max_sl_points: float = 80.0,
    max_pending_bars: int = 10,
    atr_mult: float = 0.9,
    pb_atr_mult: float = 1.0,
    stage: str = "stage1",
) -> Dict[str, Any]:
    return {
        "stage": stage,
        "entry_mode": entry_mode,
        "time_window": time_window,
        "signal_filter": signal_filter,
        "sl_mode": sl_mode,
        "tp_mode": tp_mode,
        "tp1_rr": float(tp1_rr),
        "default_rr": float(default_rr),
        "isq_mode": bool(isq_mode),
        "add_on_mode": bool(add_on_mode),
        "min_sl_points": float(min_sl_points),
        "max_sl_points": float(max_sl_points),
        "max_pending_bars": int(max_pending_bars),
        "atr_mult": float(atr_mult),
        "pb_atr_mult": float(pb_atr_mult),
    }


def parent_group_pnls(trades: List[Dict[str, Any]]) -> np.ndarray:
    if not trades:
        return np.array([], dtype=float)
    df_t = pd.DataFrame(trades)
    if "position_id" in df_t.columns and (df_t["position_id"].fillna(0) >= 1).any():
        return df_t.groupby("position_id", sort=False)["pnl"].sum().to_numpy(dtype=float)
    return df_t["pnl"].to_numpy(dtype=float)


def block_bootstrap_ci(pnls: np.ndarray, block_size: int = 5, num_bootstrap: int = 2000) -> Tuple[float, float]:
    n = len(pnls)
    if n == 0:
        return 0.0, 0.0
    b = max(1, min(block_size, n))
    rng = np.random.default_rng(42)
    num_blocks = int(np.ceil(n / b))
    starts = rng.integers(0, n, size=(num_bootstrap, num_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = idx.reshape(num_bootstrap, num_blocks * b)[:, :n]
    means = pnls[samples].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_six_gates(
    cfg: Dict[str, Any],
    datasets: Optional[Dict[Tuple[float, float], Dict[str, pd.DataFrame]]],
    n_eff: int,
    smoke: bool = False,
) -> Dict[str, Any]:
    ds_map = datasets if datasets is not None else _WORKER_DATASETS
    det_key = (float(cfg["atr_mult"]), float(cfg["pb_atr_mult"]))
    ds = ds_map[det_key]
    rep = _WORKER_REPORTER if datasets is None else Reporter(output_dir=str(ROOT / "scratch"))

    # Gate 1 & 2: IS / OOS / 18m on both paths
    m_is_o, _ = run_single_backtest(ds["IS"], cfg, "ohlc", rep)
    m_is_r, _ = run_single_backtest(ds["IS"], cfg, "reverse_ohlc", rep)
    m_oos_o, _ = run_single_backtest(ds["OOS"], cfg, "ohlc", rep)
    m_oos_r, _ = run_single_backtest(ds["OOS"], cfg, "reverse_ohlc", rep)
    m_all_o, tr_all_o = run_single_backtest(ds["ALL"], cfg, "ohlc", rep)
    m_all_r, _ = run_single_backtest(ds["ALL"], cfg, "reverse_ohlc", rep)

    pf_is_o = 999.0 if m_is_o["profit_factor"] == "Infinity" else float(m_is_o["profit_factor"])
    gate1 = (
        m_is_o["net_profit"] > 0
        and m_is_r["net_profit"] > 0
        and m_is_o["total_trades"] >= (5 if smoke else 30)
        and pf_is_o >= 1.15
    )
    gate2 = (
        m_is_o["net_profit"] > 0
        and m_is_r["net_profit"] > 0
        and m_oos_o["net_profit"] > 0
        and m_oos_r["net_profit"] > 0
        and m_all_o["net_profit"] > 0
        and m_all_r["net_profit"] > 0
    )

    # Gate 3: Sub-periods 2025 H1, 2025 H2, 2026 H1 + Monthly win rate
    df_all = ds["ALL"]
    sub_periods = {
        "2025_H1": df_all[df_all["ts"] < "2025-07-01"].reset_index(drop=True),
        "2025_H2": df_all[(df_all["ts"] >= "2025-07-01") & (df_all["ts"] < "2026-01-01")].reset_index(drop=True),
        "2026_H1": df_all[df_all["ts"] >= "2026-01-01"].reset_index(drop=True),
    }
    sub_metrics = {}
    for name, df_sub in sub_periods.items():
        ms, _ = run_single_backtest(df_sub, cfg, "ohlc", rep)
        msr, _ = run_single_backtest(df_sub, cfg, "reverse_ohlc", rep)
        sub_metrics[name] = (ms, msr)

    if tr_all_o:
        df_tr = pd.DataFrame(tr_all_o)
        df_tr["exit_month"] = pd.to_datetime(df_tr["exit_time"]).dt.to_period("M")
        pos_df = df_tr.groupby("position_id", sort=False).agg(pnl=("pnl", "sum"), exit_month=("exit_month", "last"))
        monthly = pos_df.groupby("exit_month")["pnl"].sum()
        monthly_wr = float((monthly > 0).mean() * 100.0) if len(monthly) else 0.0
        n_months = int(len(monthly))
    else:
        monthly_wr, n_months = 0.0, 0
    gate3 = (
        all(sub_metrics[k][0]["net_profit"] > 0 and sub_metrics[k][1]["net_profit"] > 0 for k in ("2025_H1", "2025_H2", "2026_H1"))
        and monthly_wr >= 50.0
    )

    # Gate 4: Rolling WFA (3m IS -> 1m OOS)
    min_m = df_all["ts"].min().to_period("M")
    max_m = df_all["ts"].max().to_period("M")
    months = pd.period_range(min_m, max_m, freq="M")
    wfa_pnls_o, wfa_pnls_r, wfa_trades_o = [], [], []
    if not smoke and len(months) >= 5:
        rr_field = "tp1_rr" if cfg["tp_mode"] == "two_stage" else "default_rr"
        rr_cands = [1.5, 2.0, 2.5, 3.0] if cfg["tp_mode"] == "two_stage" else [2.0, 3.0, 4.8, 6.0]
        for idx in range(3, len(months)):
            is_start = months[idx - 3].start_time
            oos_start = months[idx].start_time
            oos_end = (months[idx] + 1).start_time
            df_w_is = df_all[(df_all["ts"] >= is_start) & (df_all["ts"] < oos_start)].reset_index(drop=True)
            df_w_oos = df_all[(df_all["ts"] >= oos_start) & (df_all["ts"] < oos_end)].reset_index(drop=True)
            if df_w_oos.empty or df_w_is.empty:
                continue
            best_rr = cfg[rr_field]
            best_is_pnl = -float("inf")
            for r_val in rr_cands:
                c_try = dict(cfg)
                c_try[rr_field] = r_val
                mw, _ = run_single_backtest(df_w_is, c_try, "ohlc", rep)
                if mw["net_profit"] > best_is_pnl:
                    best_is_pnl = mw["net_profit"]
                    best_rr = r_val
            c_oos = dict(cfg)
            c_oos[rr_field] = best_rr
            mo, _ = run_single_backtest(df_w_oos, c_oos, "ohlc", rep)
            mr, _ = run_single_backtest(df_w_oos, c_oos, "reverse_ohlc", rep)
            wfa_pnls_o.append(float(mo["net_profit"]))
            wfa_pnls_r.append(float(mr["net_profit"]))
            wfa_trades_o.append(int(mo["total_trades"]))
    wfa_win_rate = float(np.mean([p > 0 for p in wfa_pnls_o]) * 100.0) if wfa_pnls_o else 0.0
    wfa_active = sum(1 for t in wfa_trades_o if t > 0)
    wfa_active_wr = float(np.mean([p > 0 for p, t in zip(wfa_pnls_o, wfa_trades_o) if t > 0]) * 100.0) if wfa_active else 0.0
    wfa_oos_sum = float(sum(wfa_pnls_o))
    wfa_oos_rev_sum = float(sum(wfa_pnls_r))
    gate4 = bool(wfa_pnls_o) and wfa_win_rate >= 50.0 and wfa_oos_sum > 0 and wfa_oos_rev_sum > 0

    # Gate 5: Parameter Plateau Score (1D + cross neighbor perturbations)
    neighbors: List[Dict[str, Any]] = []
    rr_field = "tp1_rr" if cfg["tp_mode"] == "two_stage" else "default_rr"
    rr0 = float(cfg[rr_field])
    for drr in (-0.5, 0.0, 0.5):
        c = dict(cfg)
        c[rr_field] = max(1.0, rr0 + drr)
        neighbors.append(c)
    for dmax in (-15.0, 15.0):
        c = dict(cfg)
        c["max_sl_points"] = max(c["min_sl_points"] + 10.0, c["max_sl_points"] + dmax)
        neighbors.append(c)
    for dmin in (-5.0, 5.0):
        c = dict(cfg)
        c["min_sl_points"] = max(5.0, min(c["max_sl_points"] - 10.0, c["min_sl_points"] + dmin))
        neighbors.append(c)
    if cfg["entry_mode"] == "limit":
        for dpend in (-5, 5):
            c = dict(cfg)
            c["max_pending_bars"] = max(1, int(c["max_pending_bars"]) + dpend)
            neighbors.append(c)
    for am in (0.7, 0.9, 1.1):
        if abs(am - float(cfg["atr_mult"])) <= 0.21 and (am, float(cfg["pb_atr_mult"])) in ds_map:
            c = dict(cfg)
            c["atr_mult"] = am
            neighbors.append(c)
    # Cross pairs on top sensitivity axes
    for drr in (-0.5, 0.5):
        for dmax in (-15.0, 15.0):
            c = dict(cfg)
            c[rr_field] = max(1.0, rr0 + drr)
            c["max_sl_points"] = max(c["min_sl_points"] + 10.0, c["max_sl_points"] + dmax)
            neighbors.append(c)

    # Deduplicate neighbors
    uniq_nb: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for nb in neighbors:
        uniq_nb[cfg_key(nb)] = nb
    nb_list = list(uniq_nb.values())
    nb_18m_pass, nb_oos_pass = 0, 0
    for nb in nb_list:
        nk = (float(nb["atr_mult"]), float(nb["pb_atr_mult"]))
        nds = ds_map[nk]
        m18o, _ = run_single_backtest(nds["ALL"], nb, "ohlc", rep)
        m18r, _ = run_single_backtest(nds["ALL"], nb, "reverse_ohlc", rep)
        mooso, _ = run_single_backtest(nds["OOS"], nb, "ohlc", rep)
        moosr, _ = run_single_backtest(nds["OOS"], nb, "reverse_ohlc", rep)
        if m18o["net_profit"] > 0 and m18r["net_profit"] > 0:
            nb_18m_pass += 1
        if mooso["net_profit"] > 0 and moosr["net_profit"] > 0:
            nb_oos_pass += 1
    plateau_18m = (nb_18m_pass / len(nb_list) * 100.0) if nb_list else 0.0
    plateau_oos = (nb_oos_pass / len(nb_list) * 100.0) if nb_list else 0.0
    gate5 = plateau_18m >= 70.0 and plateau_oos >= 70.0

    # Gate 6: Parent-position Bootstrap / Block Bootstrap / MCPT / Bonferroni
    sv = StatsValidator(point_value=FUTURES_POINT_VALUE, slippage=SLIPPAGE_POINTS, commission=COMMISSION_FEE)
    boot_iid = sv.run_bootstrap_ci(tr_all_o, num_bootstrap=2000)
    num_perm = 500 if smoke else 2000
    mcpt = sv.run_mcpt(tr_all_o, num_permutations=num_perm)
    bonf_alpha_exact = 0.05 / max(1, n_eff)
    bonf_passed = bool(mcpt["p_value"] < bonf_alpha_exact)
    pnls_parent = parent_group_pnls(tr_all_o)
    blk5_low, blk5_high = block_bootstrap_ci(pnls_parent, block_size=5, num_bootstrap=2000)
    blk10_low, blk10_high = block_bootstrap_ci(pnls_parent, block_size=10, num_bootstrap=2000)
    gate6 = bool(boot_iid["passed"] and blk5_low > 0.0 and blk10_low > 0.0 and bonf_passed)

    return {
        "cfg": cfg,
        "IS_ohlc": m_is_o,
        "IS_rev": m_is_r,
        "OOS_ohlc": m_oos_o,
        "OOS_rev": m_oos_r,
        "ALL_ohlc": m_all_o,
        "ALL_rev": m_all_r,
        "sub_metrics": sub_metrics,
        "monthly_wr": round(monthly_wr, 1),
        "n_months": n_months,
        "wfa_months": len(wfa_pnls_o),
        "wfa_active_months": wfa_active,
        "wfa_win_rate": round(wfa_win_rate, 1),
        "wfa_active_wr": round(wfa_active_wr, 1),
        "wfa_oos_sum": round(wfa_oos_sum, 1),
        "wfa_oos_rev_sum": round(wfa_oos_rev_sum, 1),
        "plateau_n": len(nb_list),
        "plateau_18m_pct": round(plateau_18m, 1),
        "plateau_oos_pct": round(plateau_oos, 1),
        "boot_iid_ci": (boot_iid["low_ci"], boot_iid["high_ci"]),
        "boot_blk_ci": (round(blk5_low, 1), round(blk5_high, 1)),
        "boot_blk10_ci": (round(blk10_low, 1), round(blk10_high, 1)),
        "mcpt_p": mcpt["p_value"],
        "bonf_alpha_exact": bonf_alpha_exact,
        "bonf_passed": bonf_passed,
        "gates": (gate1, gate2, gate3, gate4, gate5, gate6),
    }


def _eval_gates_worker(args_tuple: Tuple[Dict[str, Any], int, bool]) -> Dict[str, Any]:
    cfg, n_eff, smoke = args_tuple
    return evaluate_six_gates(cfg, None, n_eff=n_eff, smoke=smoke)


def _load_rows_from_csv(csv_path: Path) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV for --stage4-only: {csv_path}")
    df = pd.read_csv(csv_path)
    rows: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    metric_prefixes = ("IS_ohlc", "IS_reverse_ohlc", "OOS_ohlc", "OOS_reverse_ohlc")
    for rec in df.to_dict(orient="records"):
        cfg = make_cfg(
            entry_mode=str(rec["entry_mode"]),
            time_window=str(rec["time_window"]),
            signal_filter=str(rec["signal_filter"]),
            sl_mode=str(rec["sl_mode"]),
            tp_mode=str(rec["tp_mode"]),
            tp1_rr=float(rec["tp1_rr"]),
            default_rr=float(rec["default_rr"]),
            isq_mode=bool(rec["isq_mode"]),
            add_on_mode=bool(rec["add_on_mode"]),
            min_sl_points=float(rec["min_sl_points"]),
            max_sl_points=float(rec["max_sl_points"]),
            max_pending_bars=int(rec["max_pending_bars"]),
            atr_mult=float(rec["atr_mult"]),
            pb_atr_mult=float(rec["pb_atr_mult"]),
            stage=str(rec["stage"]),
        )
        for pfx in metric_prefixes:
            pnl_col = f"{pfx}_pnl"
            if pnl_col in rec and pd.notna(rec[pnl_col]):
                cfg[pnl_col] = float(rec[pnl_col])
                cfg[f"{pfx}_trades"] = int(rec[f"{pfx}_trades"])
                cfg[f"{pfx}_legs"] = int(rec[f"{pfx}_legs"])
                cfg[f"{pfx}_wr"] = float(rec[f"{pfx}_wr"])
                cfg[f"{pfx}_pf"] = float(rec[f"{pfx}_pf"])
                cfg[f"{pfx}_mdd"] = float(rec[f"{pfx}_mdd"])
        rows[cfg_key(cfg)] = cfg
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="11-param SMC robust scan & 6 anti-luck gates")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on a 6-week slice")
    parser.add_argument("--stage4-only", action="store_true", help="Load existing robust_11param_results.csv and run Stage 4 only")
    parser.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    args = parser.parse_args()

    t_start = time.time()
    print(f"=== Loading {DATA_CSV.name} (smoke={args.smoke}, stage4_only={args.stage4_only}, workers={args.workers}) ===", flush=True)
    df_raw = pd.read_csv(DATA_CSV, parse_dates=["ts"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df_norm = normalize_1m_timestamps(df_raw)
    if args.smoke:
        df_norm = df_norm[(df_norm["ts"] >= "2025-11-15") & (df_norm["ts"] < "2026-01-16")].reset_index(drop=True)
    print(f"Normalized 1M rows: {len(df_norm)} ({df_norm['ts'].min()} ~ {df_norm['ts'].max()})")

    head_cfg = make_cfg(stage="head_baseline")
    atr_mults = [0.7, 0.9, 1.1]
    pb_mults = [1.0] if args.smoke else [0.8, 1.0, 1.4]
    datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}

    if args.stage4_only and not args.smoke:
        all_rows = _load_rows_from_csv(OUT_CSV)
        print(f"Loaded {len(all_rows)} rows from {OUT_CSV}")
        det_tasks = [(df_norm, am, pm) for am in atr_mults for pm in pb_mults]
        print(f"Precomputing {len(det_tasks)} SMCDetector grids in parallel...")
        t_d = time.time()
        with ProcessPoolExecutor(max_workers=min(len(det_tasks), args.workers)) as pool:
            for key_det, df_det in pool.map(compute_detector_df, det_tasks):
                datasets[key_det] = {
                    "ALL": df_det,
                    "IS": df_det[df_det["ts"] < IS_CUTOFF].reset_index(drop=True),
                    "OOS": df_det[df_det["ts"] >= IS_CUTOFF].reset_index(drop=True),
                }
        print(f"All {len(datasets)} detector grids ready in {time.time() - t_d:.2f}s")
    else:
        # Precompute default detector (0.9, 1.0)
        t_det = time.time()
        _, df_default = compute_detector_df((df_norm, 0.9, 1.0))
        datasets[(0.9, 1.0)] = {
            "ALL": df_default,
            "IS": df_default[df_default["ts"] < IS_CUTOFF].reset_index(drop=True),
            "OOS": df_default[df_default["ts"] >= IS_CUTOFF].reset_index(drop=True),
        }
        print(f"Default SMCDetector (0.9, 1.0) ready in {time.time() - t_det:.2f}s "
              f"(IS={len(datasets[(0.9,1.0)]['IS'])}, OOS={len(datasets[(0.9,1.0)]['OOS'])})")

        # ------------------------------------------------------------------
        # Stage 1: Core Strategy + Signal + R:R Grid on default detector
        # ------------------------------------------------------------------
        if args.smoke:
            tp_rr_options = [("two_stage", 2.0, 4.8), ("single", 2.0, 4.8)]
            time_list = ["09:00-11:00", "All"]
            sig_list = ["all_123_star", "only_23_star_no_sweep"]
            sl_list = ["single"]
            isq_list = [True]
        else:
            tp_rr_options = [
                ("two_stage", 1.5, 4.8),
                ("two_stage", 2.0, 4.8),
                ("two_stage", 2.5, 4.8),
                ("two_stage", 3.0, 4.8),
                ("single", 2.0, 2.0),
                ("single", 2.0, 3.0),
                ("single", 2.0, 4.8),
                ("single", 2.0, 6.0),
            ]
            time_list = list(TIME_WINDOWS.keys())
            sig_list = SIGNAL_FILTERS
            sl_list = ["single", "two_stage"]
            isq_list = [True, False]

        stage1_cfgs: List[Dict[str, Any]] = []
        for entry_mode in ["limit", "market"]:
            for tw in time_list:
                for sf in sig_list:
                    add_ons = [False] if sf in ("only_2_star_mss", "only_3_star_cisd") else ([True] if args.smoke else [True, False])
                    for sl_mode in sl_list:
                        for tp_mode, tp1_rr, def_rr in tp_rr_options:
                            for isq in isq_list:
                                for addon in add_ons:
                                    stage1_cfgs.append(
                                        make_cfg(
                                            entry_mode=entry_mode,
                                            time_window=tw,
                                            signal_filter=sf,
                                            sl_mode=sl_mode,
                                            tp_mode=tp_mode,
                                            tp1_rr=tp1_rr,
                                            default_rr=def_rr,
                                            isq_mode=isq,
                                            add_on_mode=addon,
                                            stage="stage1_core",
                                        )
                                    )

        all_rows = {}

        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(datasets,)) as pool:
            print(f"\n[Stage 1a] Running {len(stage1_cfgs)} core configs on IS (ohlc)...")
            t_s1 = time.time()
            futs = [pool.submit(_eval_task, (c, ("IS:ohlc",))) for c in stage1_cfgs]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows[cfg_key(row)] = row
            print(f"[Stage 1a] IS ohlc complete in {time.time() - t_s1:.2f}s")

            # Select all IS>0 (with >=15 trades, capped at 600) + top 30 IS PnL + HEAD default for reverse_ohlc + OOS
            s1_sorted = sorted(all_rows.values(), key=lambda r: (r["IS_ohlc_pnl"], r["IS_ohlc_pf"]), reverse=True)
            eval_s1_full: List[Dict[str, Any]] = []
            seen_s1 = set()
            for r in s1_sorted:
                if r["IS_ohlc_pnl"] > 0 and r["IS_ohlc_trades"] >= (2 if args.smoke else 15):
                    k = cfg_key(r)
                    if k not in seen_s1:
                        seen_s1.add(k)
                        eval_s1_full.append(r)
                    if len(eval_s1_full) >= 600:
                        break
            for r in s1_sorted[:30]:
                k = cfg_key(r)
                if k not in seen_s1:
                    seen_s1.add(k)
                    eval_s1_full.append(r)
            if cfg_key(head_cfg) not in seen_s1:
                eval_s1_full.append(head_cfg)

            print(f"[Stage 1b] Evaluating IS:reverse_ohlc + OOS (ohlc & reverse_ohlc) on {len(eval_s1_full)} candidates...")
            t_s1b = time.time()
            futs = [pool.submit(_eval_task, (c, ("IS:ohlc", "IS:reverse_ohlc", "OOS:ohlc", "OOS:reverse_ohlc"))) for c in eval_s1_full]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows[cfg_key(row)] = row
            print(f"[Stage 1b] Complete in {time.time() - t_s1b:.2f}s")

            # Stage 2: Risk / Execution Grid (min_sl, max_sl, max_pending) on top IS profiles
            s1b_list = [r for r in all_rows.values() if "IS_reverse_ohlc_pnl" in r]
            s1b_list.sort(key=lambda r: (min(r["IS_ohlc_pnl"], r["IS_reverse_ohlc_pnl"]), r["IS_ohlc_pf"]), reverse=True)
            top_profiles: List[Dict[str, Any]] = []
            seen_prof = set()
            max_prof = 2 if args.smoke else 8
            for r in s1b_list:
                sig = (r["entry_mode"], r["time_window"], r["signal_filter"], r["tp_mode"])
                if sig not in seen_prof or len(top_profiles) < max_prof:
                    seen_prof.add(sig)
                    top_profiles.append(r)
                if len(top_profiles) >= max_prof:
                    break
            if cfg_key(head_cfg) not in {cfg_key(p) for p in top_profiles}:
                top_profiles.append(all_rows[cfg_key(head_cfg)])

            stage2_cfgs: List[Dict[str, Any]] = []
            min_sls = [15.0, 20.0, 30.0] if not args.smoke else [15.0, 20.0]
            max_sls = [50.0, 80.0, 110.0] if not args.smoke else [50.0, 80.0]
            for p in top_profiles:
                pends = [10] if p["entry_mode"] == "market" else ([5, 10] if args.smoke else [5, 10, 20])
                for mns in min_sls:
                    for mxs in max_sls:
                        for mpb in pends:
                            c = make_cfg(
                                entry_mode=p["entry_mode"],
                                time_window=p["time_window"],
                                signal_filter=p["signal_filter"],
                                sl_mode=p["sl_mode"],
                                tp_mode=p["tp_mode"],
                                tp1_rr=p["tp1_rr"],
                                default_rr=p["default_rr"],
                                isq_mode=p["isq_mode"],
                                add_on_mode=p["add_on_mode"],
                                min_sl_points=mns,
                                max_sl_points=mxs,
                                max_pending_bars=mpb,
                                stage="stage2_risk",
                            )
                            if cfg_key(c) not in all_rows:
                                stage2_cfgs.append(c)

            stage2_uniq = list({cfg_key(c): c for c in stage2_cfgs}.values())
            print(f"\n[Stage 2] Running {len(stage2_uniq)} risk/pending refinements across IS & OOS (dual paths)...")
            t_s2 = time.time()
            futs = [pool.submit(_eval_task, (c, ("IS:ohlc", "IS:reverse_ohlc", "OOS:ohlc", "OOS:reverse_ohlc"))) for c in stage2_uniq]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows[cfg_key(row)] = row
            print(f"[Stage 2] Complete in {time.time() - t_s2:.2f}s")

        # ------------------------------------------------------------------
        # Stage 3: Outer SMCDetector Sensitivity (atr_mult x pullback_buffer_atr_mult)
        # ------------------------------------------------------------------
        missing_det = [(df_norm, am, pm) for am in atr_mults for pm in pb_mults if (am, pm) not in datasets]
        if missing_det:
            print(f"\n[Stage 3a] Precomputing {len(missing_det)} outer SMCDetector grids in parallel...")
            t_d = time.time()
            with ProcessPoolExecutor(max_workers=min(len(missing_det), args.workers)) as pool:
                for key_det, df_det in pool.map(compute_detector_df, missing_det):
                    datasets[key_det] = {
                        "ALL": df_det,
                        "IS": df_det[df_det["ts"] < IS_CUTOFF].reset_index(drop=True),
                        "OOS": df_det[df_det["ts"] >= IS_CUTOFF].reset_index(drop=True),
                    }
            print(f"[Stage 3a] Outer detector grids computed in {time.time() - t_d:.2f}s")

        # Pick top 12 IS dual-path performers + HEAD for outer detector sensitivity
        full_eval_rows = [r for r in all_rows.values() if "IS_reverse_ohlc_pnl" in r]
        full_eval_rows.sort(key=lambda r: (min(r["IS_ohlc_pnl"], r["IS_reverse_ohlc_pnl"]), r["IS_ohlc_pf"]), reverse=True)
        top_for_s3 = full_eval_rows[: (3 if args.smoke else 12)]
        if cfg_key(head_cfg) not in {cfg_key(x) for x in top_for_s3}:
            top_for_s3.append(all_rows[cfg_key(head_cfg)])

        stage3_cfgs: List[Dict[str, Any]] = []
        for base in top_for_s3:
            for am in atr_mults:
                for pm in pb_mults:
                    c = make_cfg(
                        entry_mode=base["entry_mode"],
                        time_window=base["time_window"],
                        signal_filter=base["signal_filter"],
                        sl_mode=base["sl_mode"],
                        tp_mode=base["tp_mode"],
                        tp1_rr=base["tp1_rr"],
                        default_rr=base["default_rr"],
                        isq_mode=base["isq_mode"],
                        add_on_mode=base["add_on_mode"],
                        min_sl_points=base["min_sl_points"],
                        max_sl_points=base["max_sl_points"],
                        max_pending_bars=base["max_pending_bars"],
                        atr_mult=am,
                        pb_atr_mult=pm,
                        stage="stage3_detector",
                    )
                    if cfg_key(c) not in all_rows:
                        stage3_cfgs.append(c)

        stage3_uniq = list({cfg_key(c): c for c in stage3_cfgs}.values())
        print(f"[Stage 3b] Evaluating {len(stage3_uniq)} outer detector combinations across IS & OOS (dual paths)...")
        t_s3 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(datasets,)) as pool:
            futs = [pool.submit(_eval_task, (c, ("IS:ohlc", "IS:reverse_ohlc", "OOS:ohlc", "OOS:reverse_ohlc"))) for c in stage3_uniq]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows[cfg_key(row)] = row
        print(f"[Stage 3b] Complete in {time.time() - t_s3:.2f}s")

        # Save full CSV
        df_out = pd.DataFrame(list(all_rows.values()))
        if "IS_reverse_ohlc_pnl" not in df_out.columns:
            df_out["IS_reverse_ohlc_pnl"] = np.nan
        df_out = df_out.sort_values(
            by=["IS_ohlc_pnl", "IS_reverse_ohlc_pnl"], ascending=[False, False], na_position="last"
        ).reset_index(drop=True)
        if not args.smoke:
            df_out.to_csv(OUT_CSV, index=False)
            print(f"\nSaved {len(df_out)} scanned rows to {OUT_CSV}")

    # ------------------------------------------------------------------
    # Stage 4: Six Anti-Luck Gates Audit
    # ------------------------------------------------------------------
    min_tr_g1 = 5 if args.smoke else 30
    gate1_cands = [
        r for r in all_rows.values()
        if r.get("IS_reverse_ohlc_pnl", -1e9) > 0
        and r.get("IS_ohlc_pnl", -1e9) > 0
        and r.get("IS_ohlc_trades", 0) >= min_tr_g1
        and r.get("IS_ohlc_pf", 0.0) >= 1.15
    ]
    gate1_cands.sort(key=lambda r: (min(r["IS_ohlc_pnl"], r["IS_reverse_ohlc_pnl"]), r["IS_ohlc_pf"]), reverse=True)
    gate2_cands = [
        r for r in gate1_cands
        if r.get("OOS_ohlc_pnl", -1e9) > 0 and r.get("OOS_reverse_ohlc_pnl", -1e9) > 0
    ]
    print(f"\n[Gate 1 Summary] Passing Gate 1 (IS dual-path > 0, trades>={min_tr_g1}, PF>=1.15): {len(gate1_cands)} / {len(all_rows)}")
    print(f"[Gate 1+2 Summary] Gate 1 candidates also surviving 2026 OOS dual-path > 0: {len(gate2_cands)} / {len(gate1_cands)}")

    # Audit diverse set: Top IS Gate1 + Top 18m (Gate1+2) + Top worst-segment (Gate1+2) + Top IS overall + HEAD
    audit_list: List[Dict[str, Any]] = []
    audit_tags: Dict[Tuple[Any, ...], List[str]] = {}

    def _add_audit(cand: Dict[str, Any], label: str) -> None:
        k = cfg_key(cand)
        if k not in audit_tags:
            audit_tags[k] = [label]
            audit_list.append(cand)
        elif label not in audit_tags[k]:
            audit_tags[k].append(label)

    for r in gate1_cands[: (2 if args.smoke else 8)]:
        _add_audit(r, "IS_TOP")
    g2_by_18m = sorted(
        gate2_cands,
        key=lambda r: min(r["IS_ohlc_pnl"] + r["OOS_ohlc_pnl"], r["IS_reverse_ohlc_pnl"] + r["OOS_reverse_ohlc_pnl"]),
        reverse=True,
    )
    for r in g2_by_18m[: (2 if args.smoke else 8)]:
        _add_audit(r, "ALL18M_TOP")
    g2_by_minseg = sorted(
        gate2_cands,
        key=lambda r: min(r["IS_ohlc_pnl"], r["IS_reverse_ohlc_pnl"], r["OOS_ohlc_pnl"], r["OOS_reverse_ohlc_pnl"]),
        reverse=True,
    )
    for r in g2_by_minseg[: (2 if args.smoke else 5)]:
        _add_audit(r, "ROBUST_TOP")
    for r in sorted([x for x in all_rows.values() if "IS_reverse_ohlc_pnl" in x], key=lambda x: x["IS_ohlc_pnl"], reverse=True)[:3]:
        _add_audit(r, "OVERALL_IS")
    if cfg_key(head_cfg) in all_rows:
        _add_audit(all_rows[cfg_key(head_cfg)], "HEAD_DEFAULT")

    n_eff = len(all_rows)
    print(f"\n[Stage 4] Running 6 Anti-Luck Gates in parallel on {len(audit_list)} selected candidates (N_eff={n_eff})...")
    t_s4 = time.time()
    eval_results: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    if args.smoke:
        for c in audit_list:
            ev = evaluate_six_gates(c, datasets, n_eff=n_eff, smoke=True)
            eval_results[cfg_key(c)] = ev
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(audit_list)), initializer=_init_worker, initargs=(datasets,)) as pool:
            futs = [pool.submit(_eval_gates_worker, (c, n_eff, False)) for c in audit_list]
            for fut in as_completed(futs):
                ev = fut.result()
                eval_results[cfg_key(ev["cfg"])] = ev
    print(f"[Stage 4] Complete in {time.time() - t_s4:.2f}s")

    stage4_rows: List[Dict[str, Any]] = []
    for idx, c in enumerate(audit_list, 1):
        k = cfg_key(c)
        ev = eval_results[k]
        g = ev["gates"]
        tag_str = "|".join(audit_tags[k])
        print(f"\n--- CAND_{idx} [{tag_str}] | Gates={sum(g)}/6 {['PASS' if x else 'FAIL' for x in g]} ---")
        print(
            f"  Params: entry={c['entry_mode']}, win={c['time_window']}, sig={c['signal_filter']}, "
            f"sl={c['sl_mode']}, tp={c['tp_mode']}, tp1={c['tp1_rr']}, rr={c['default_rr']}, "
            f"isq={c['isq_mode']}, addon={c['add_on_mode']}, sl_rng=[{c['min_sl_points']},{c['max_sl_points']}], "
            f"pend={c['max_pending_bars']}, atr={c['atr_mult']}, pb_atr={c['pb_atr_mult']}"
        )
        print(
            f"  IS (2025): ohlc={ev['IS_ohlc']['net_profit']:+,.0f} (T={ev['IS_ohlc']['total_trades']}, WR={ev['IS_ohlc']['win_rate']}%, PF={ev['IS_ohlc']['profit_factor']}, MDD={ev['IS_ohlc']['max_drawdown_pct']}%) "
            f"| rev={ev['IS_rev']['net_profit']:+,.0f}"
        )
        print(
            f"  OOS(2026): ohlc={ev['OOS_ohlc']['net_profit']:+,.0f} (T={ev['OOS_ohlc']['total_trades']}, WR={ev['OOS_ohlc']['win_rate']}%, PF={ev['OOS_ohlc']['profit_factor']}, MDD={ev['OOS_ohlc']['max_drawdown_pct']}%) "
            f"| rev={ev['OOS_rev']['net_profit']:+,.0f}"
        )
        print(
            f"  18m Total: ohlc={ev['ALL_ohlc']['net_profit']:+,.0f} (T={ev['ALL_ohlc']['total_trades']}, legs={ev['ALL_ohlc']['total_legs']}, WR={ev['ALL_ohlc']['win_rate']}%, PF={ev['ALL_ohlc']['profit_factor']}, MDD={ev['ALL_ohlc']['max_drawdown_pct']}%) "
            f"| rev={ev['ALL_rev']['net_profit']:+,.0f}"
        )
        sm = ev["sub_metrics"]
        print(
            f"  Gate3 Sub: "
            f"25H1={sm['2025_H1'][0]['net_profit']:+,.0f}(T={sm['2025_H1'][0]['total_trades']},WR={sm['2025_H1'][0]['win_rate']}%,PF={sm['2025_H1'][0]['profit_factor']},MDD={sm['2025_H1'][0]['max_drawdown_pct']}%) | "
            f"25H2={sm['2025_H2'][0]['net_profit']:+,.0f}(T={sm['2025_H2'][0]['total_trades']},WR={sm['2025_H2'][0]['win_rate']}%,PF={sm['2025_H2'][0]['profit_factor']},MDD={sm['2025_H2'][0]['max_drawdown_pct']}%) | "
            f"26H1={sm['2026_H1'][0]['net_profit']:+,.0f}(T={sm['2026_H1'][0]['total_trades']},WR={sm['2026_H1'][0]['win_rate']}%,PF={sm['2026_H1'][0]['profit_factor']},MDD={sm['2026_H1'][0]['max_drawdown_pct']}%) | "
            f"MonthlyWR={ev['monthly_wr']}%({ev['n_months']}m)"
        )
        print(
            f"  Gate4 WFA: {ev['wfa_win_rate']}% ({ev['wfa_months']}m OOS, active={ev['wfa_active_months']}m, activeWR={ev['wfa_active_wr']}%), sum_ohlc={ev['wfa_oos_sum']:+,.0f}, sum_rev={ev['wfa_oos_rev_sum']:+,.0f}"
        )
        print(
            f"  Gate5 Plateau ({ev['plateau_n']} nb): 18m={ev['plateau_18m_pct']}%, OOS={ev['plateau_oos_pct']}%"
        )
        print(
            f"  Gate6 Stats: IID_CI={ev['boot_iid_ci']}, Blk5_CI={ev['boot_blk_ci']}, Blk10_CI={ev['boot_blk10_ci']}, "
            f"MCPT_p={ev['mcpt_p']}, Bonf_a={ev['bonf_alpha_exact']:.6f} (pass={ev['bonf_passed']})"
        )

        row_s4: Dict[str, Any] = {
            "cand_id": f"CAND_{idx}",
            "tags": tag_str,
            "gates_passed": int(sum(g)),
            "gate1": bool(g[0]),
            "gate2": bool(g[1]),
            "gate3": bool(g[2]),
            "gate4": bool(g[3]),
            "gate5": bool(g[4]),
            "gate6": bool(g[5]),
            **{f"param_{pf}": c[pf] for pf in (
                "entry_mode", "time_window", "signal_filter", "sl_mode", "tp_mode",
                "tp1_rr", "default_rr", "isq_mode", "add_on_mode",
                "min_sl_points", "max_sl_points", "max_pending_bars", "atr_mult", "pb_atr_mult",
            )},
            "IS_ohlc_pnl": ev["IS_ohlc"]["net_profit"],
            "IS_rev_pnl": ev["IS_rev"]["net_profit"],
            "IS_trades": ev["IS_ohlc"]["total_trades"],
            "IS_wr": ev["IS_ohlc"]["win_rate"],
            "IS_pf": ev["IS_ohlc"]["profit_factor"],
            "IS_mdd": ev["IS_ohlc"]["max_drawdown_pct"],
            "OOS_ohlc_pnl": ev["OOS_ohlc"]["net_profit"],
            "OOS_rev_pnl": ev["OOS_rev"]["net_profit"],
            "OOS_trades": ev["OOS_ohlc"]["total_trades"],
            "OOS_wr": ev["OOS_ohlc"]["win_rate"],
            "OOS_pf": ev["OOS_ohlc"]["profit_factor"],
            "OOS_mdd": ev["OOS_ohlc"]["max_drawdown_pct"],
            "ALL_ohlc_pnl": ev["ALL_ohlc"]["net_profit"],
            "ALL_rev_pnl": ev["ALL_rev"]["net_profit"],
            "ALL_trades": ev["ALL_ohlc"]["total_trades"],
            "ALL_legs": ev["ALL_ohlc"]["total_legs"],
            "ALL_wr": ev["ALL_ohlc"]["win_rate"],
            "ALL_pf": ev["ALL_ohlc"]["profit_factor"],
            "ALL_mdd": ev["ALL_ohlc"]["max_drawdown_pct"],
            "H1_25_pnl": sm["2025_H1"][0]["net_profit"],
            "H1_25_rev_pnl": sm["2025_H1"][1]["net_profit"],
            "H1_25_trades": sm["2025_H1"][0]["total_trades"],
            "H1_25_wr": sm["2025_H1"][0]["win_rate"],
            "H1_25_pf": sm["2025_H1"][0]["profit_factor"],
            "H1_25_mdd": sm["2025_H1"][0]["max_drawdown_pct"],
            "H2_25_pnl": sm["2025_H2"][0]["net_profit"],
            "H2_25_rev_pnl": sm["2025_H2"][1]["net_profit"],
            "H2_25_trades": sm["2025_H2"][0]["total_trades"],
            "H2_25_wr": sm["2025_H2"][0]["win_rate"],
            "H2_25_pf": sm["2025_H2"][0]["profit_factor"],
            "H2_25_mdd": sm["2025_H2"][0]["max_drawdown_pct"],
            "H1_26_pnl": sm["2026_H1"][0]["net_profit"],
            "H1_26_rev_pnl": sm["2026_H1"][1]["net_profit"],
            "H1_26_trades": sm["2026_H1"][0]["total_trades"],
            "H1_26_wr": sm["2026_H1"][0]["win_rate"],
            "H1_26_pf": sm["2026_H1"][0]["profit_factor"],
            "H1_26_mdd": sm["2026_H1"][0]["max_drawdown_pct"],
            "monthly_wr": ev["monthly_wr"],
            "n_months": ev["n_months"],
            "wfa_months": ev["wfa_months"],
            "wfa_active_months": ev["wfa_active_months"],
            "wfa_win_rate": ev["wfa_win_rate"],
            "wfa_active_wr": ev["wfa_active_wr"],
            "wfa_oos_sum": ev["wfa_oos_sum"],
            "wfa_oos_rev_sum": ev["wfa_oos_rev_sum"],
            "plateau_n": ev["plateau_n"],
            "plateau_18m_pct": ev["plateau_18m_pct"],
            "plateau_oos_pct": ev["plateau_oos_pct"],
            "boot_iid_low": ev["boot_iid_ci"][0],
            "boot_iid_high": ev["boot_iid_ci"][1],
            "boot_blk5_low": ev["boot_blk_ci"][0],
            "boot_blk5_high": ev["boot_blk_ci"][1],
            "boot_blk10_low": ev["boot_blk10_ci"][0],
            "boot_blk10_high": ev["boot_blk10_ci"][1],
            "mcpt_p": ev["mcpt_p"],
            "bonf_alpha_exact": ev["bonf_alpha_exact"],
            "bonf_passed": ev["bonf_passed"],
        }
        stage4_rows.append(row_s4)

    if not args.smoke and stage4_rows:
        pd.DataFrame(stage4_rows).to_csv(STAGE4_CSV, index=False)
        print(f"\nSaved Stage 4 audit ({len(stage4_rows)} candidates) to {STAGE4_CSV}")

    print(f"\nTotal elapsed: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
