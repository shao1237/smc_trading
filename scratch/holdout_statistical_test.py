# -*- coding: utf-8 -*-
"""
2026-07-03 ~ 2026-11-26 純樣本外盲測 (Holdout) 與全 22 個月統計顯著性檢定。
嚴格唯讀 data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv 與 smc_trader/*，
僅輸出 scratch/holdout_statistical_results.csv。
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

DATA_22M_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-11-26.csv"
OUT_CSV = ROOT / "scratch" / "holdout_statistical_results.csv"

IS_END = pd.Timestamp("2026-01-01 00:00:00")
HOLDOUT_START = pd.Timestamp("2026-07-03 00:00:00")

SIGNAL_COLS = [
    "sweep_low",
    "sweep_high",
    "mss_bullish",
    "mss_bearish",
    "cisd_bullish",
    "cisd_bearish",
]

_WORKER_DATASETS: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}
_WORKER_REPORTER = Reporter(output_dir=str(ROOT / "scratch"))


def _init_worker(datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]]) -> None:
    global _WORKER_DATASETS
    _WORKER_DATASETS = datasets


def compute_detector_df(args: Tuple[pd.DataFrame, float, float]) -> Tuple[Tuple[float, float], pd.DataFrame]:
    """Run 5M + 1M SMCDetector on normalized full 22m data to avoid warmup truncation."""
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


def prepare_df_for_rule(df: pd.DataFrame, signal_filter: str, rule_mode: str) -> Tuple[pd.DataFrame, bool, int]:
    """Prepare DataFrame & Backtester(time_filter, min_signal_level) for standard vs masked rules."""
    out = df.copy(deep=False)
    if rule_mode == "standard":
        if signal_filter == "all_123_star":
            return out, True, 1
        if signal_filter == "only_23_star_no_sweep":
            return out, True, 2
        if signal_filter == "only_2_star_mss":
            out["sweep_low"] = False
            out["sweep_high"] = False
            out["cisd_bullish"] = False
            out["cisd_bearish"] = False
            return out, True, 2
        raise ValueError(f"Unsupported signal_filter: {signal_filter}")

    if rule_mode == "masked":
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
        elif signal_filter != "all_123_star":
            raise ValueError(f"Unsupported signal_filter: {signal_filter}")
        return out, False, 1

    raise ValueError(f"Unknown rule_mode: {rule_mode}")


def run_backtest(
    df_slice: pd.DataFrame,
    cfg: Dict[str, Any],
    intrabar_path: str,
    rule_mode: str,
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

    df_in, time_filter, min_sig_lvl = prepare_df_for_rule(df_slice, cfg["signal_filter"], rule_mode)
    add_on_mode = bool(cfg["add_on_mode"])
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
        entry_mode=str(cfg["entry_mode"]),
        sl_mode=str(cfg["sl_mode"]),
        tp_mode=str(cfg["tp_mode"]),
        isq_mode=bool(cfg["isq_mode"]),
        add_on_mode=add_on_mode,
        max_position_lots=3 if add_on_mode else 2,
        intrabar_path=intrabar_path,
        min_signal_level=min_sig_lvl,
    )
    trades, _ = bt.run(df_in)
    eq = [{"ts": df_in["ts"].iloc[0], "equity": INITIAL_CAPITAL, "balance": INITIAL_CAPITAL}]
    for t in trades:
        eq.append({"ts": t["exit_time"], "equity": t["balance_after"], "balance": t["balance_after"]})
    rep = reporter or _WORKER_REPORTER
    metrics = rep.calculate_metrics(trades, eq, INITIAL_CAPITAL)
    return metrics, trades


def parent_group_pnls(trades: List[Dict[str, Any]]) -> np.ndarray:
    if not trades:
        return np.array([], dtype=float)
    df_t = pd.DataFrame(trades)
    if "position_id" in df_t.columns and (df_t["position_id"].fillna(0) >= 1).any():
        return df_t.groupby("position_id", sort=False)["pnl"].sum().to_numpy(dtype=float)
    return df_t["pnl"].to_numpy(dtype=float)


def block_bootstrap_ci(pnls: np.ndarray, block_size: int, num_bootstrap: int = 2000) -> Tuple[float, float]:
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


def cfg_key(cfg: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        cfg["entry_mode"],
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


def build_locked_candidates() -> List[Dict[str, Any]]:
    """Pre-locked Phase 3 plateau family (CAND_7..CAND_16), ISQ controls, and HEAD baselines."""
    def make(
        cid: str,
        family: str,
        signal_filter: str = "only_2_star_mss",
        sl_mode: str = "two_stage",
        tp_mode: str = "single",
        tp1_rr: float = 2.0,
        default_rr: float = 3.0,
        isq_mode: bool = False,
        add_on_mode: bool = False,
        min_sl_points: float = 20.0,
        max_sl_points: float = 110.0,
        max_pending_bars: int = 5,
        atr_mult: float = 0.9,
        pb_atr_mult: float = 1.0,
    ) -> Dict[str, Any]:
        return {
            "cand_id": cid,
            "family": family,
            "entry_mode": "limit",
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

    cands = [
        make("HEAD_DEFAULT", "baseline", "all_123_star", "single", "two_stage", 2.0, 4.8, True, True, 20.0, 80.0, 10, 0.9, 1.0),
        make("HEAD_NO_SWEEP", "baseline", "only_23_star_no_sweep", "single", "two_stage", 2.0, 4.8, True, True, 20.0, 80.0, 10, 0.9, 1.0),
        make("CAND_7", "plateau", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, False, False, 20.0, 80.0, 5, 0.9, 1.4),
        make("CAND_8", "plateau", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, False, False, 20.0, 110.0, 5, 0.9, 1.4),
        make("CAND_9", "plateau", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, False, True, 20.0, 110.0, 20, 0.9, 1.0),
        make("CAND_10", "plateau", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, False, False, 20.0, 110.0, 20, 0.9, 1.0),
        make("CAND_11", "plateau", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, False, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_12", "plateau", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, False, True, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_13", "plateau", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, False, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_14", "plateau", "only_2_star_mss", "two_stage", "single", 2.0, 3.0, False, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_15", "plateau", "only_2_star_mss", "two_stage", "single", 2.0, 3.0, False, False, 20.0, 110.0, 20, 0.9, 1.0),
        make("CAND_16", "plateau", "only_2_star_mss", "two_stage", "single", 2.0, 3.0, False, False, 20.0, 110.0, 10, 0.9, 1.0),
        # Intraday-safe (isq_mode=True) controls
        make("CAND_7_ISQ", "isq_ctrl", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, True, False, 20.0, 80.0, 5, 0.9, 1.4),
        make("CAND_8_ISQ", "isq_ctrl", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, True, False, 20.0, 110.0, 5, 0.9, 1.4),
        make("CAND_9_ISQ", "isq_ctrl", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, True, False, 20.0, 110.0, 20, 0.9, 1.0),
        make("CAND_11_ISQ", "isq_ctrl", "only_2_star_mss", "two_stage", "two_stage", 3.0, 4.8, True, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_12_ISQ", "isq_ctrl", "only_23_star_no_sweep", "two_stage", "single", 2.0, 3.0, True, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_14_ISQ", "isq_ctrl", "only_2_star_mss", "two_stage", "single", 2.0, 3.0, True, False, 20.0, 110.0, 5, 0.9, 1.0),
        make("CAND_15_ISQ", "isq_ctrl", "only_2_star_mss", "two_stage", "single", 2.0, 3.0, True, False, 20.0, 110.0, 20, 0.9, 1.0),
    ]
    return cands


def compute_stats_bundle(trades: List[Dict[str, Any]], num_perm: int) -> Dict[str, Any]:
    sv = StatsValidator(point_value=FUTURES_POINT_VALUE, slippage=SLIPPAGE_POINTS, commission=COMMISSION_FEE)
    boot_iid = sv.run_bootstrap_ci(trades, num_bootstrap=2000)
    mcpt = sv.run_mcpt(trades, num_permutations=num_perm)
    pnls = parent_group_pnls(trades)
    blk5 = block_bootstrap_ci(pnls, block_size=5, num_bootstrap=2000)
    blk10 = block_bootstrap_ci(pnls, block_size=10, num_bootstrap=2000)
    return {
        "n_parent": int(len(pnls)),
        "mean_pnl": round(float(pnls.mean()), 1) if len(pnls) else 0.0,
        "iid_low": float(boot_iid["low_ci"]),
        "iid_high": float(boot_iid["high_ci"]),
        "blk5_low": round(blk5[0], 1),
        "blk5_high": round(blk5[1], 1),
        "blk10_low": round(blk10[0], 1),
        "blk10_high": round(blk10[1], 1),
        "mcpt_p": float(mcpt["p_value"]),
    }


def evaluate_candidate(args_tuple: Tuple[Dict[str, Any], str, bool]) -> Dict[str, Any]:
    cfg, rule_mode, smoke = args_tuple
    ds = _WORKER_DATASETS[(float(cfg["atr_mult"]), float(cfg["pb_atr_mult"]))]
    rep = _WORKER_REPORTER

    # Sub-periods & full 22m
    m_is_o, _ = run_backtest(ds["IS_2025"], cfg, "ohlc", rule_mode, rep)
    m_is_r, _ = run_backtest(ds["IS_2025"], cfg, "reverse_ohlc", rule_mode, rep)
    m_26h1_o, _ = run_backtest(ds["H1_2026"], cfg, "ohlc", rule_mode, rep)
    m_26h1_r, _ = run_backtest(ds["H1_2026"], cfg, "reverse_ohlc", rule_mode, rep)
    m_hold_o, tr_hold_o = run_backtest(ds["HOLDOUT"], cfg, "ohlc", rule_mode, rep)
    m_hold_r, _ = run_backtest(ds["HOLDOUT"], cfg, "reverse_ohlc", rule_mode, rep)
    m_25h1_o, _ = run_backtest(ds["H1_2025"], cfg, "ohlc", rule_mode, rep)
    m_25h1_r, _ = run_backtest(ds["H1_2025"], cfg, "reverse_ohlc", rule_mode, rep)
    m_25h2_o, _ = run_backtest(ds["H2_2025"], cfg, "ohlc", rule_mode, rep)
    m_25h2_r, _ = run_backtest(ds["H2_2025"], cfg, "reverse_ohlc", rule_mode, rep)
    m_all_o, tr_all_o = run_backtest(ds["ALL"], cfg, "ohlc", rule_mode, rep)
    m_all_r, _ = run_backtest(ds["ALL"], cfg, "reverse_ohlc", rule_mode, rep)

    # Monthly win rate over 22m
    if tr_all_o:
        df_tr = pd.DataFrame(tr_all_o)
        df_tr["exit_month"] = pd.to_datetime(df_tr["exit_time"]).dt.to_period("M")
        pos_df = df_tr.groupby("position_id", sort=False).agg(pnl=("pnl", "sum"), exit_month=("exit_month", "last"))
        monthly = pos_df.groupby("exit_month")["pnl"].sum()
        monthly_wr = float((monthly > 0).mean() * 100.0) if len(monthly) else 0.0
        n_months = int(len(monthly))
    else:
        monthly_wr, n_months = 0.0, 0

    # Gate 1..3 (updated for 4 regimes over 22m)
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
        and m_26h1_o["net_profit"] > 0
        and m_26h1_r["net_profit"] > 0
        and m_hold_o["net_profit"] > 0
        and m_hold_r["net_profit"] > 0
        and m_all_o["net_profit"] > 0
        and m_all_r["net_profit"] > 0
    )
    gate3 = (
        m_25h1_o["net_profit"] > 0 and m_25h1_r["net_profit"] > 0
        and m_25h2_o["net_profit"] > 0 and m_25h2_r["net_profit"] > 0
        and m_26h1_o["net_profit"] > 0 and m_26h1_r["net_profit"] > 0
        and m_hold_o["net_profit"] > 0 and m_hold_r["net_profit"] > 0
        and monthly_wr >= 50.0
    )

    # Gate 4: Extended Rolling WFA (3m IS -> 1m OOS through 2026-11)
    df_all = ds["ALL"]
    months = pd.period_range(df_all["ts"].min().to_period("M"), df_all["ts"].max().to_period("M"), freq="M")
    wfa_o, wfa_r, wfa_hold_o, wfa_hold_r = [], [], [], []
    if not smoke and len(months) >= 5:
        rr_field = "tp1_rr" if cfg["tp_mode"] == "two_stage" else "default_rr"
        rr_cands = [1.5, 2.0, 2.5, 3.0] if cfg["tp_mode"] == "two_stage" else [2.0, 3.0, 4.8, 6.0]
        for idx in range(3, len(months)):
            is_start = months[idx - 3].start_time
            oos_start = months[idx].start_time
            oos_end = (months[idx] + 1).start_time
            df_w_is = df_all[(df_all["ts"] >= is_start) & (df_all["ts"] < oos_start)].reset_index(drop=True)
            df_w_oos = df_all[(df_all["ts"] >= oos_start) & (df_all["ts"] < oos_end)].reset_index(drop=True)
            if df_w_is.empty or df_w_oos.empty:
                continue
            best_rr = cfg[rr_field]
            best_is_pnl = -float("inf")
            for rv in rr_cands:
                c_try = dict(cfg)
                c_try[rr_field] = rv
                mw, _ = run_backtest(df_w_is, c_try, "ohlc", rule_mode, rep)
                if mw["net_profit"] > best_is_pnl:
                    best_is_pnl = mw["net_profit"]
                    best_rr = rv
            c_oos = dict(cfg)
            c_oos[rr_field] = best_rr
            mo, _ = run_backtest(df_w_oos, c_oos, "ohlc", rule_mode, rep)
            mr, _ = run_backtest(df_w_oos, c_oos, "reverse_ohlc", rule_mode, rep)
            wfa_o.append(float(mo["net_profit"]))
            wfa_r.append(float(mr["net_profit"]))
            if months[idx] >= pd.Period("2026-07", freq="M"):
                wfa_hold_o.append(float(mo["net_profit"]))
                wfa_hold_r.append(float(mr["net_profit"]))
    wfa_wr = float(np.mean([p > 0 for p in wfa_o]) * 100.0) if wfa_o else 0.0
    wfa_sum_o, wfa_sum_r = float(sum(wfa_o)), float(sum(wfa_r))
    wfa_hold_wr = float(np.mean([p > 0 for p in wfa_hold_o]) * 100.0) if wfa_hold_o else 0.0
    gate4 = bool(wfa_o) and wfa_wr >= 50.0 and wfa_sum_o > 0 and wfa_sum_r > 0

    # Gate 5: Parameter Plateau Score (15 neighbors across Holdout, 2026 OOS, and 22m Full)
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
    for dpend in (-5, 5):
        c = dict(cfg)
        c["max_pending_bars"] = max(1, int(c["max_pending_bars"]) + dpend)
        neighbors.append(c)
    for am in (0.7, 0.9, 1.1):
        if abs(am - float(cfg["atr_mult"])) <= 0.21 and (am, float(cfg["pb_atr_mult"])) in _WORKER_DATASETS:
            c = dict(cfg)
            c["atr_mult"] = am
            neighbors.append(c)
    for drr in (-0.5, 0.5):
        for dmax in (-15.0, 15.0):
            c = dict(cfg)
            c[rr_field] = max(1.0, rr0 + drr)
            c["max_sl_points"] = max(c["min_sl_points"] + 10.0, c["max_sl_points"] + dmax)
            neighbors.append(c)

    uniq_nb = {cfg_key(nb): nb for nb in neighbors}
    nb_list = list(uniq_nb.values())
    nb_hold_pass, nb_26_pass, nb_22m_pass = 0, 0, 0
    for nb in nb_list:
        nds = _WORKER_DATASETS[(float(nb["atr_mult"]), float(nb["pb_atr_mult"]))]
        mho, _ = run_backtest(nds["HOLDOUT"], nb, "ohlc", rule_mode, rep)
        mhr, _ = run_backtest(nds["HOLDOUT"], nb, "reverse_ohlc", rule_mode, rep)
        m26o, _ = run_backtest(nds["OOS_2026"], nb, "ohlc", rule_mode, rep)
        m26r, _ = run_backtest(nds["OOS_2026"], nb, "reverse_ohlc", rule_mode, rep)
        m22o, _ = run_backtest(nds["ALL"], nb, "ohlc", rule_mode, rep)
        m22r, _ = run_backtest(nds["ALL"], nb, "reverse_ohlc", rule_mode, rep)
        if mho["net_profit"] > 0 and mhr["net_profit"] > 0:
            nb_hold_pass += 1
        if m26o["net_profit"] > 0 and m26r["net_profit"] > 0:
            nb_26_pass += 1
        if m22o["net_profit"] > 0 and m22r["net_profit"] > 0:
            nb_22m_pass += 1

    plat_hold = (nb_hold_pass / len(nb_list) * 100.0) if nb_list else 0.0
    plat_26 = (nb_26_pass / len(nb_list) * 100.0) if nb_list else 0.0
    plat_22m = (nb_22m_pass / len(nb_list) * 100.0) if nb_list else 0.0
    gate5 = plat_22m >= 70.0 and plat_26 >= 70.0 and plat_hold >= 70.0

    # Gate 6: Holdout-only & 22m full parent-position Bootstrap / Block Bootstrap / MCPT
    num_perm_hold = 500 if smoke else 2000
    num_perm_22m = 500 if smoke else 5000
    st_hold = compute_stats_bundle(tr_hold_o, num_perm=num_perm_hold)
    st_22m = compute_stats_bundle(tr_all_o, num_perm=num_perm_22m)

    bonf_10_22m = st_22m["mcpt_p"] < (0.05 / 10.0)
    bonf_64_22m = st_22m["mcpt_p"] < (0.05 / 64.0)
    bonf_2258_22m = st_22m["mcpt_p"] < (0.05 / 2258.0)
    gate6_22m_strict = bool(
        st_22m["iid_low"] > 0.0
        and st_22m["blk5_low"] > 0.0
        and st_22m["blk10_low"] > 0.0
        and bonf_2258_22m
    )
    gate6_22m_n10 = bool(
        st_22m["iid_low"] > 0.0
        and st_22m["blk5_low"] > 0.0
        and st_22m["blk10_low"] > 0.0
        and bonf_10_22m
    )

    return {
        "cand_id": cfg["cand_id"],
        "family": cfg["family"],
        "rule_mode": rule_mode,
        "signal_filter": cfg["signal_filter"],
        "sl_mode": cfg["sl_mode"],
        "tp_mode": cfg["tp_mode"],
        "tp1_rr": cfg["tp1_rr"],
        "default_rr": cfg["default_rr"],
        "isq_mode": cfg["isq_mode"],
        "add_on_mode": cfg["add_on_mode"],
        "min_sl_points": cfg["min_sl_points"],
        "max_sl_points": cfg["max_sl_points"],
        "max_pending_bars": cfg["max_pending_bars"],
        "atr_mult": cfg["atr_mult"],
        "pb_atr_mult": cfg["pb_atr_mult"],
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
        "gate5": gate5,
        "gate6_22m_n10": gate6_22m_n10,
        "gate6_22m_strict": gate6_22m_strict,
        # Sub-periods
        "IS_25_ohlc": m_is_o["net_profit"],
        "IS_25_rev": m_is_r["net_profit"],
        "IS_25_trades": m_is_o["total_trades"],
        "IS_25_wr": m_is_o["win_rate"],
        "IS_25_pf": m_is_o["profit_factor"],
        "H1_25_ohlc": m_25h1_o["net_profit"],
        "H1_25_rev": m_25h1_r["net_profit"],
        "H1_25_trades": m_25h1_o["total_trades"],
        "H1_25_wr": m_25h1_o["win_rate"],
        "H1_25_pf": m_25h1_o["profit_factor"],
        "H1_25_mdd": m_25h1_o["max_drawdown_pct"],
        "H2_25_ohlc": m_25h2_o["net_profit"],
        "H2_25_rev": m_25h2_r["net_profit"],
        "H2_25_trades": m_25h2_o["total_trades"],
        "H2_25_wr": m_25h2_o["win_rate"],
        "H2_25_pf": m_25h2_o["profit_factor"],
        "H2_25_mdd": m_25h2_o["max_drawdown_pct"],
        "H1_26_ohlc": m_26h1_o["net_profit"],
        "H1_26_rev": m_26h1_r["net_profit"],
        "H1_26_trades": m_26h1_o["total_trades"],
        "H1_26_wr": m_26h1_o["win_rate"],
        "H1_26_pf": m_26h1_o["profit_factor"],
        "H1_26_mdd": m_26h1_o["max_drawdown_pct"],
        # Holdout (2026-07-03 ~ 2026-11-26)
        "HOLD_ohlc": m_hold_o["net_profit"],
        "HOLD_rev": m_hold_r["net_profit"],
        "HOLD_dual_pass": bool(m_hold_o["net_profit"] > 0 and m_hold_r["net_profit"] > 0),
        "HOLD_trades": m_hold_o["total_trades"],
        "HOLD_legs": m_hold_o["total_legs"],
        "HOLD_wr": m_hold_o["win_rate"],
        "HOLD_pf": m_hold_o["profit_factor"],
        "HOLD_mdd": m_hold_o["max_drawdown_pct"],
        "HOLD_mean_pnl": st_hold["mean_pnl"],
        "HOLD_iid_low": st_hold["iid_low"],
        "HOLD_iid_high": st_hold["iid_high"],
        "HOLD_blk5_low": st_hold["blk5_low"],
        "HOLD_blk5_high": st_hold["blk5_high"],
        "HOLD_blk10_low": st_hold["blk10_low"],
        "HOLD_blk10_high": st_hold["blk10_high"],
        "HOLD_mcpt_p": st_hold["mcpt_p"],
        "HOLD_pass_n1": bool(st_hold["mcpt_p"] < 0.05),
        "HOLD_pass_n10": bool(st_hold["mcpt_p"] < 0.005),
        # Full 22m
        "ALL22_ohlc": m_all_o["net_profit"],
        "ALL22_rev": m_all_r["net_profit"],
        "ALL22_trades": m_all_o["total_trades"],
        "ALL22_legs": m_all_o["total_legs"],
        "ALL22_wr": m_all_o["win_rate"],
        "ALL22_pf": m_all_o["profit_factor"],
        "ALL22_mdd": m_all_o["max_drawdown_pct"],
        "monthly_wr": round(monthly_wr, 1),
        "n_months": n_months,
        "wfa_months": len(wfa_o),
        "wfa_wr": round(wfa_wr, 1),
        "wfa_sum_ohlc": round(wfa_sum_o, 1),
        "wfa_sum_rev": round(wfa_sum_r, 1),
        "wfa_hold_months": len(wfa_hold_o),
        "wfa_hold_wr": round(wfa_hold_wr, 1),
        "wfa_hold_sum_ohlc": round(sum(wfa_hold_o), 1),
        "wfa_hold_sum_rev": round(sum(wfa_hold_r), 1),
        "plateau_n": len(nb_list),
        "plateau_hold_pct": round(plat_hold, 1),
        "plateau_26_pct": round(plat_26, 1),
        "plateau_22m_pct": round(plat_22m, 1),
        "ALL22_mean_pnl": st_22m["mean_pnl"],
        "ALL22_iid_low": st_22m["iid_low"],
        "ALL22_iid_high": st_22m["iid_high"],
        "ALL22_blk5_low": st_22m["blk5_low"],
        "ALL22_blk5_high": st_22m["blk5_high"],
        "ALL22_blk10_low": st_22m["blk10_low"],
        "ALL22_blk10_high": st_22m["blk10_high"],
        "ALL22_mcpt_p": st_22m["mcpt_p"],
        "bonf_10_pass": bonf_10_22m,
        "bonf_64_pass": bonf_64_22m,
        "bonf_2258_pass": bonf_2258_22m,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="2026 Jul-Nov blind holdout & 22m statistical test")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run on a reduced date range")
    parser.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== Loading {DATA_22M_CSV.name} (smoke={args.smoke}, workers={args.workers}) ===")
    df_raw = pd.read_csv(DATA_22M_CSV, parse_dates=["ts"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df_norm = normalize_1m_timestamps(df_raw)
    if args.smoke:
        df_norm = df_norm[df_norm["ts"] >= "2026-05-01"].reset_index(drop=True)
    print(f"Normalized 1M rows: {len(df_norm)} ({df_norm['ts'].min()} ~ {df_norm['ts'].max()})")

    # Precompute detector grids needed by candidates and Gate 5 neighbors: [0.7, 0.9, 1.1] x [1.0, 1.4]
    det_keys = [(am, pm) for am in (0.7, 0.9, 1.1) for pm in (1.0, 1.4)]
    det_tasks = [(df_norm, am, pm) for am, pm in det_keys]
    datasets: Dict[Tuple[float, float], Dict[str, pd.DataFrame]] = {}
    t_det = time.time()
    with ProcessPoolExecutor(max_workers=min(len(det_tasks), args.workers)) as pool:
        for key_det, df_det in pool.map(compute_detector_df, det_tasks):
            datasets[key_det] = {
                "ALL": df_det,
                "IS_2025": df_det[df_det["ts"] < IS_END].reset_index(drop=True),
                "H1_2025": df_det[df_det["ts"] < pd.Timestamp("2025-07-01 00:00:00")].reset_index(drop=True),
                "H2_2025": df_det[(df_det["ts"] >= pd.Timestamp("2025-07-01 00:00:00")) & (df_det["ts"] < IS_END)].reset_index(drop=True),
                "H1_2026": df_det[(df_det["ts"] >= IS_END) & (df_det["ts"] < HOLDOUT_START)].reset_index(drop=True),
                "OOS_2026": df_det[df_det["ts"] >= IS_END].reset_index(drop=True),
                "HOLDOUT": df_det[df_det["ts"] >= HOLDOUT_START].reset_index(drop=True),
            }
    print(f"All {len(datasets)} SMCDetector grids computed in {time.time() - t_det:.2f}s")
    d0 = datasets[(0.9, 1.0)]
    print(f"Slice sizes -> ALL={len(d0['ALL'])}, IS_2025={len(d0['IS_2025'])}, H1_2026={len(d0['H1_2026'])}, HOLDOUT={len(d0['HOLDOUT'])}")

    cands = build_locked_candidates()
    tasks: List[Tuple[Dict[str, Any], str, bool]] = []
    for c in cands:
        tasks.append((c, "standard", args.smoke))
    # Also run masked comparison on baselines and core 10 plateau candidates
    for c in cands:
        if c["family"] in ("baseline", "plateau"):
            tasks.append((c, "masked", args.smoke))

    print(f"\nRunning {len(tasks)} candidate-rule evaluations in parallel...")
    t_eval = time.time()
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), initializer=_init_worker, initargs=(datasets,)) as pool:
        futs = [pool.submit(evaluate_candidate, tk) for tk in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())
    order_map = {c["cand_id"]: idx for idx, c in enumerate(cands)}
    results.sort(key=lambda r: (0 if r["rule_mode"] == "standard" else 1, order_map[r["cand_id"]]))
    print(f"Evaluations complete in {time.time() - t_eval:.2f}s")

    df_res = pd.DataFrame(results)
    if not args.smoke:
        df_res.to_csv(OUT_CSV, index=False)
        print(f"Saved {len(df_res)} rows to {OUT_CSV}")

    # Summary printouts
    for rmode in ("standard", "masked"):
        sub = df_res[df_res["rule_mode"] == rmode]
        plat = sub[sub["family"] == "plateau"]
        surv = int(plat["HOLD_dual_pass"].sum())
        print(f"\n=== [{rmode.upper()}] Holdout (2026-07-03 ~ 2026-11-26) Plateau Survival: {surv} / {len(plat)} ===")
        for _, row in sub.iterrows():
            print(
                f"  {row['cand_id']:<13} | Hold: ohlc={row['HOLD_ohlc']:+8,.0f}, rev={row['HOLD_rev']:+8,.0f} "
                f"(T={int(row['HOLD_trades']):3d}, WR={row['HOLD_wr']:5.1f}%, PF={row['HOLD_pf']}, MDD={row['HOLD_mdd']:5.2f}%, "
                f"IID=[{row['HOLD_iid_low']:+6.1f},{row['HOLD_iid_high']:+6.1f}], p={row['HOLD_mcpt_p']:.4f}) "
                f"| 22m: ohlc={row['ALL22_ohlc']:+9,.0f}, rev={row['ALL22_rev']:+9,.0f} "
                f"(T={int(row['ALL22_trades']):3d}, WR={row['ALL22_wr']:5.1f}%, PF={row['ALL22_pf']}, MDD={row['ALL22_mdd']:5.2f}%, "
                f"IID=[{row['ALL22_iid_low']:+6.1f},{row['ALL22_iid_high']:+6.1f}], Blk5=[{row['ALL22_blk5_low']:+6.1f},{row['ALL22_blk5_high']:+6.1f}], "
                f"Blk10=[{row['ALL22_blk10_low']:+6.1f},{row['ALL22_blk10_high']:+6.1f}], p={row['ALL22_mcpt_p']:.4f}) "
                f"| WFA={row['wfa_wr']}%({row['wfa_sum_ohlc']:+,.0f}) | Plat(H/26/22m)={row['plateau_hold_pct']}/{row['plateau_26_pct']}/{row['plateau_22m_pct']}%"
            )

    print(f"\nTotal elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
