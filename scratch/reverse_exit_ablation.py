# -*- coding: utf-8 -*-
"""
Reverse-Exit Ablation Study (V0-V5) on SMC Trading Strategy.

Strict read-only with respect to smc_trader/*, test_*, data/*, and data_cache/*.
Outputs:
  - scratch/reverse_exit_ablation_summary.csv
  - scratch/reverse_exit_exits_breakdown.csv
  - scratch/reverse_exit_counterfactual.csv
  - scratch/reverse_exit_monthly_vol.csv
"""
import copy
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
HOLDOUT_STATS_CSV = ROOT / "scratch" / "holdout_statistical_results.csv"

OUT_SUMMARY_CSV = ROOT / "scratch" / "reverse_exit_ablation_summary.csv"
OUT_EXITS_CSV = ROOT / "scratch" / "reverse_exit_exits_breakdown.csv"
OUT_CF_CSV = ROOT / "scratch" / "reverse_exit_counterfactual.csv"
OUT_MONTHLY_CSV = ROOT / "scratch" / "reverse_exit_monthly_vol.csv"

IS_END = pd.Timestamp("2026-01-01 00:00:00")
H1_25_END = pd.Timestamp("2025-07-01 00:00:00")
HOLDOUT_START = pd.Timestamp("2026-07-03 00:00:00")

SIGNAL_COLS = [
    "sweep_low",
    "sweep_high",
    "mss_bullish",
    "mss_bearish",
    "cisd_bullish",
    "cisd_bearish",
]

VARIANTS = ["V0", "V1", "V1_NO_PEND", "V2", "V3", "V4", "V5", "MASKED"]
MAIN_VARIANTS = ["V0", "V1", "V2", "V3", "V4", "V5"]


def build_candidates() -> List[Dict[str, Any]]:
    def make(
        cid: str,
        role: str,
        signal_filter: str,
        tp_mode: str,
        tp1_rr: float,
        default_rr: float,
        max_sl_points: float,
        max_pending_bars: int,
        pb_atr_mult: float,
        add_on_mode: bool = False,
    ) -> Dict[str, Any]:
        return {
            "cand_id": cid,
            "role": role,
            "signal_filter": signal_filter,
            "entry_mode": "limit",
            "sl_mode": "two_stage",
            "tp_mode": tp_mode,
            "tp1_rr": float(tp1_rr),
            "default_rr": float(default_rr),
            "isq_mode": False,
            "add_on_mode": bool(add_on_mode),
            "min_sl_points": 20.0,
            "max_sl_points": float(max_sl_points),
            "max_pending_bars": int(max_pending_bars),
            "atr_mult": 0.9,
            "pb_atr_mult": float(pb_atr_mult),
        }

    return [
        make("CAND_7", "target_runner", "only_2_star_mss", "two_stage", 3.0, 4.8, 80.0, 5, 1.4, False),
        make("CAND_8", "target_runner", "only_2_star_mss", "two_stage", 3.0, 4.8, 110.0, 5, 1.4, False),
        make("CAND_11", "target_runner", "only_2_star_mss", "two_stage", 3.0, 4.8, 110.0, 5, 1.0, False),
        # Note: CAND_9 and CAND_10 are identical when min_signal_level=2, keeping add_on_mode=True matches CAND_9 row
        make("CAND_9", "control_single_tp", "only_23_star_no_sweep", "single", 2.0, 3.0, 110.0, 20, 1.0, True),
        make("CAND_15", "control_single_tp", "only_2_star_mss", "single", 2.0, 3.0, 110.0, 20, 1.0, False),
    ]


class AblationBacktester(Backtester):
    """Backtester subclass exposing clean reverse-exit ablation switches & counterfactual capture."""

    def __init__(
        self,
        *args: Any,
        reverse_mode: str = "V0",
        allowed_entry_levels: Tuple[int, ...] = (1, 2, 3),
        record_reverse_events: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if reverse_mode not in ("V0", "V1", "V1_NO_PEND", "V2", "V3", "V4", "V5", "MASKED"):
            raise ValueError(f"Unsupported reverse_mode: {reverse_mode}")
        self.reverse_mode = reverse_mode
        self.allowed_entry_levels = allowed_entry_levels
        self.record_reverse_events = record_reverse_events
        self.reverse_events: List[Dict[str, Any]] = []

    def reset(self) -> None:
        super().reset()
        self.reverse_events = []

    def run_ablation(self, df_1m: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        self.reset()
        n = len(df_1m)
        if n == 0:
            return [], df_1m

        close_arr = df_1m["close"].to_numpy()
        open_arr = df_1m["open"].to_numpy()
        high_arr = df_1m["high"].to_numpy()
        low_arr = df_1m["low"].to_numpy()
        ts_series = pd.to_datetime(df_1m["ts"])
        ts_arr = ts_series.to_numpy()
        sec_arr = (ts_series.dt.hour * 3600 + ts_series.dt.minute * 60 + ts_series.dt.second).to_numpy()

        def bool_column(name: str) -> np.ndarray:
            return df_1m[name].fillna(False).to_numpy() if name in df_1m else np.zeros(n, dtype=bool)

        mss_bullish, mss_bearish = bool_column("mss_bullish"), bool_column("mss_bearish")
        cisd_bullish, cisd_bearish = bool_column("cisd_bullish"), bool_column("cisd_bearish")
        sweep_low, sweep_high = bool_column("sweep_low"), bool_column("sweep_high")
        trend_5m = df_1m["trend_5m"].to_numpy()
        is_volatile = df_1m["is_volatile"].fillna(True).to_numpy() if "is_volatile" in df_1m else np.ones(n, dtype=bool)

        is_1m_bearish_all = mss_bearish | cisd_bearish | sweep_high
        is_1m_bullish_all = mss_bullish | cisd_bullish | sweep_low
        is_1m_bearish_nosweep = mss_bearish | cisd_bearish
        is_1m_bullish_nosweep = mss_bullish | cisd_bullish

        bearish_entry_all = (trend_5m == "BEARISH") & is_1m_bearish_all
        bullish_entry_all = (trend_5m == "BULLISH") & is_1m_bullish_all
        bearish_entry_nosweep = (trend_5m == "BEARISH") & is_1m_bearish_nosweep
        bullish_entry_nosweep = (trend_5m == "BULLISH") & is_1m_bullish_nosweep

        def numeric_column(name: str) -> np.ndarray:
            return df_1m.get(name, pd.Series(np.nan, index=df_1m.index)).to_numpy()

        b_ob_low, b_ob_high = numeric_column("bullish_ob_low"), numeric_column("bullish_ob_high")
        leg_low, conf_sl = numeric_column("leg_low_1m"), numeric_column("confirmed_sl_1m")
        br_ob_high, br_ob_low = numeric_column("bearish_ob_high"), numeric_column("bearish_ob_low")
        leg_high, conf_sh = numeric_column("leg_high_1m"), numeric_column("confirmed_sh_1m")

        rm = self.reverse_mode

        for i in range(n):
            ts, bar_sec = ts_arr[i], sec_arr[i]
            for order in self.pending_orders:
                order["bars_pending"] += 1
            self.pending_orders = [order for order in self.pending_orders if order["bars_pending"] <= self.max_pending_bars]

            if self.isq_mode and self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                self.pending_orders.clear()
                for pos in list(self.positions):
                    self._close_qty(pos, close_arr[i], pos["qty"], "ISQ", ts)
                self.positions.clear()
                continue

            self._process_bar_path(open_arr[i], high_arr[i], low_arr[i], close_arr[i], ts)

            # Determine reverse signal inputs for this bar based on reverse_mode
            in_win = self.entry_start_sec <= bar_sec <= self.entry_end_sec
            if rm == "V3":
                rev_bear_1m = bool(is_1m_bearish_nosweep[i])
                rev_bull_1m = bool(is_1m_bullish_nosweep[i])
                rev_bear_5m = bool(bearish_entry_nosweep[i])
                rev_bull_5m = bool(bullish_entry_nosweep[i])
            else:
                rev_bear_1m = bool(is_1m_bearish_all[i])
                rev_bull_1m = bool(is_1m_bullish_all[i])
                rev_bear_5m = bool(bearish_entry_all[i])
                rev_bull_5m = bool(bullish_entry_all[i])

            for pos in list(self.positions):
                is_runner = (pos["stage_tp"] == 2 and self.tp_mode == "two_stage")
                if rm in ("V1", "V1_NO_PEND"):
                    pos_rev_allowed = False
                elif rm == "V2":
                    pos_rev_allowed = in_win
                elif rm == "V4":
                    pos_rev_allowed = not is_runner
                elif rm == "V5":
                    pos_rev_allowed = in_win and (not is_runner)
                else:  # V0, V3, MASKED
                    pos_rev_allowed = True

                if not pos_rev_allowed:
                    continue

                if pos["direction"] == "LONG":
                    exit_reason: Optional[str] = None
                    if is_runner and rev_bear_1m:
                        exit_reason = "Runner_Rev"
                    elif rev_bear_5m:
                        exit_reason = "Reverse"
                    if exit_reason is not None:
                        pos_snap = copy.deepcopy(pos) if self.record_reverse_events else None
                        n_before = len(self.trades)
                        self._close_qty(pos, close_arr[i], pos["qty"], exit_reason, ts)
                        if self.record_reverse_events and len(self.trades) > n_before:
                            tr = self.trades[-1]
                            trig_lvl = 3 if cisd_bearish[i] else (2 if mss_bearish[i] else 1)
                            self.reverse_events.append({
                                "bar_idx": i,
                                "ts": pd.Timestamp(ts),
                                "in_entry_win": bool(in_win),
                                "trig_signal_level": trig_lvl,
                                "trig_5m_aligned": bool(trend_5m[i] == "BEARISH"),
                                "exit_reason": exit_reason,
                                "was_runner": bool(is_runner),
                                "actual_trade": dict(tr),
                                "pos_snap": pos_snap,
                            })
                else:
                    exit_reason = None
                    if is_runner and rev_bull_1m:
                        exit_reason = "Runner_Rev"
                    elif rev_bull_5m:
                        exit_reason = "Reverse"
                    if exit_reason is not None:
                        pos_snap = copy.deepcopy(pos) if self.record_reverse_events else None
                        n_before = len(self.trades)
                        self._close_qty(pos, close_arr[i], pos["qty"], exit_reason, ts)
                        if self.record_reverse_events and len(self.trades) > n_before:
                            tr = self.trades[-1]
                            trig_lvl = 3 if cisd_bullish[i] else (2 if mss_bullish[i] else 1)
                            self.reverse_events.append({
                                "bar_idx": i,
                                "ts": pd.Timestamp(ts),
                                "in_entry_win": bool(in_win),
                                "trig_signal_level": trig_lvl,
                                "trig_5m_aligned": bool(trend_5m[i] == "BULLISH"),
                                "exit_reason": exit_reason,
                                "was_runner": bool(is_runner),
                                "actual_trade": dict(tr),
                                "pos_snap": pos_snap,
                            })

            self._remove_closed_positions()

            # Pending order cancellation on opposite 5M-aligned entry signal
            if rm != "V1_NO_PEND":
                if bearish_entry_all[i]:
                    self.pending_orders = [order for order in self.pending_orders if order["direction"] != "LONG"]
                if bullish_entry_all[i]:
                    self.pending_orders = [order for order in self.pending_orders if order["direction"] != "SHORT"]

            if i == n - 1 or (self.time_filter and not in_win) or not is_volatile[i]:
                continue

            direction: Optional[str] = None
            signal_level = 0
            if bullish_entry_all[i]:
                direction = "LONG"
                signal_level = 3 if cisd_bullish[i] else (2 if mss_bullish[i] else 1)
            elif bearish_entry_all[i]:
                direction = "SHORT"
                signal_level = 3 if cisd_bearish[i] else (2 if mss_bearish[i] else 1)
            if direction is None or signal_level < self.min_signal_level or signal_level not in self.allowed_entry_levels:
                continue

            is_addon = False
            if not self.positions and not self.pending_orders:
                can_enter = True
            elif self.add_on_mode and len(self.positions) + len(self.pending_orders) == 1:
                existing = self.positions[0] if self.positions else self.pending_orders[0]
                can_enter = (
                    existing["direction"] == direction
                    and existing["signal_level"] == 1
                    and signal_level >= 2
                    and existing.get("addon_count", 0) == 0
                    and self._as_lots(existing["qty"]) + 1 <= self.max_position_lots
                )
                is_addon = can_enter
            else:
                can_enter = False
            if not can_enter:
                continue

            order = self._build_signal_order(
                direction, close_arr[i], open_arr[i + 1], i,
                b_ob_low, b_ob_high, leg_low, conf_sl,
                br_ob_high, br_ob_low, leg_high, conf_sh,
                signal_level, ts,
            )
            if is_addon:
                order["qty"] = 1
                if not self.addon_independent_legs and self.positions:
                    pos0 = self.positions[0]
                    old_lots = self._as_lots(pos0["qty"])
                    projected_entry = (pos0["entry_price"] * old_lots + order["limit_p"]) / (old_lots + 1)
                    projected_sl_dist = (
                        (projected_entry - order["sl1"])
                        if direction == "LONG"
                        else (order["sl1"] - projected_entry)
                    )
                    if projected_sl_dist > self.max_sl_points:
                        continue
            self._apply_signal(order, is_addon)

        self.pending_orders.clear()
        last_ts, last_close = ts_arr[-1], close_arr[-1]
        for pos in list(self.positions):
            self._close_qty(pos, last_close, pos["qty"], "EOD", last_ts)
        self.positions.clear()
        return self.trades, df_1m


def prepare_inputs(df: pd.DataFrame, cfg: Dict[str, Any], track: str, variant: str) -> Tuple[pd.DataFrame, bool, int, Tuple[int, ...]]:
    """
    track='csv_standard': matches holdout_statistical_test.py (only_2_star_mss clears sweep/cisd cols).
    track='raw_standard': keeps all 1*/2*/3* columns intact for reverse exits, only filters entry stars.
    variant='MASKED': clears outside 09:00-11:00 and excluded stars, runs with time_filter=False.
    """
    out = df.copy(deep=False)
    sig = cfg["signal_filter"]

    if variant == "MASKED":
        t_series = out["ts"].dt.time
        in_win = (t_series >= dt_time(9, 0)) & (t_series <= dt_time(11, 0))
        for col in SIGNAL_COLS:
            out[col] = out[col] & in_win
        if sig == "only_23_star_no_sweep":
            out["sweep_low"] = False
            out["sweep_high"] = False
        elif sig == "only_2_star_mss":
            out["sweep_low"] = False
            out["sweep_high"] = False
            out["cisd_bullish"] = False
            out["cisd_bearish"] = False
        return out, False, 1, (1, 2, 3)

    if track == "csv_standard":
        if sig == "only_23_star_no_sweep":
            return out, True, 2, (2, 3)
        if sig == "only_2_star_mss":
            out["sweep_low"] = False
            out["sweep_high"] = False
            out["cisd_bullish"] = False
            out["cisd_bearish"] = False
            return out, True, 2, (2,)
        raise ValueError(f"Unknown signal_filter: {sig}")

    if track == "raw_standard":
        if sig == "only_23_star_no_sweep":
            return out, True, 2, (2, 3)
        if sig == "only_2_star_mss":
            return out, True, 2, (2,)
        raise ValueError(f"Unknown signal_filter: {sig}")

    raise ValueError(f"Unknown track: {track}")


def run_cfg(
    df_slice: pd.DataFrame,
    cfg: Dict[str, Any],
    track: str,
    variant: str,
    rep: Reporter,
    intrabar_path: str = "ohlc",
    record_reverse_events: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    df_in, tf, min_lv, allowed_lv = prepare_inputs(df_slice, cfg, track, variant)
    add_on = bool(cfg["add_on_mode"])
    bt = AblationBacktester(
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
        time_filter=tf,
        entry_mode=str(cfg["entry_mode"]),
        sl_mode=str(cfg["sl_mode"]),
        tp_mode=str(cfg["tp_mode"]),
        isq_mode=bool(cfg["isq_mode"]),
        add_on_mode=add_on,
        max_position_lots=3 if add_on else 2,
        intrabar_path=intrabar_path,
        min_signal_level=min_lv,
        reverse_mode=variant,
        allowed_entry_levels=allowed_lv,
        record_reverse_events=record_reverse_events,
    )
    trades, _ = bt.run_ablation(df_in)
    eq = [{"ts": df_in["ts"].iloc[0], "equity": INITIAL_CAPITAL, "balance": INITIAL_CAPITAL}]
    for t in trades:
        eq.append({"ts": t["exit_time"], "equity": t["balance_after"], "balance": t["balance_after"]})
    metrics = rep.calculate_metrics(trades, eq, INITIAL_CAPITAL)
    return metrics, trades, bt.reverse_events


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


def stats_bundle(trades: List[Dict[str, Any]], num_perm: int = 5000) -> Dict[str, Any]:
    sv = StatsValidator(point_value=FUTURES_POINT_VALUE, slippage=SLIPPAGE_POINTS, commission=COMMISSION_FEE)
    boot_iid = sv.run_bootstrap_ci(trades, num_bootstrap=2000)
    mcpt = sv.run_mcpt(trades, num_permutations=num_perm)
    pnls = parent_group_pnls(trades)
    blk5 = block_bootstrap_ci(pnls, 5, 2000)
    blk10 = block_bootstrap_ci(pnls, 10, 2000)
    return {
        "n_parent": int(len(pnls)),
        "iid_low": float(boot_iid["low_ci"]),
        "iid_high": float(boot_iid["high_ci"]),
        "blk5_low": round(blk5[0], 1),
        "blk5_high": round(blk5[1], 1),
        "blk10_low": round(blk10[0], 1),
        "blk10_high": round(blk10[1], 1),
        "mcpt_p": float(mcpt["p_value"]),
    }


def simulate_counterfactual(df_slice: pd.DataFrame, cfg: Dict[str, Any], events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Hold each V0 reverse-exited leg from bar_idx+1 onward to TP/SL/EOD with no reverse exit."""
    if not events:
        return []
    open_arr = df_slice["open"].to_numpy()
    high_arr = df_slice["high"].to_numpy()
    low_arr = df_slice["low"].to_numpy()
    close_arr = df_slice["close"].to_numpy()
    ts_series = pd.to_datetime(df_slice["ts"])
    ts_arr = ts_series.to_numpy()
    n = len(df_slice)

    rows: List[Dict[str, Any]] = []
    for ev in events:
        pos = copy.deepcopy(ev["pos_snap"])
        idx = int(ev["bar_idx"])
        act_tr = ev["actual_trade"]
        cf_bt = Backtester(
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
            sl_mode=str(cfg["sl_mode"]),
            tp_mode=str(cfg["tp_mode"]),
            isq_mode=bool(cfg["isq_mode"]),
            intrabar_path="ohlc",
        )
        cf_bt.positions = [pos]
        end_bar = n - 1
        for j in range(idx + 1, n):
            cf_bt._process_bar_path(open_arr[j], high_arr[j], low_arr[j], close_arr[j], ts_arr[j])
            cf_bt._remove_closed_positions()
            if not cf_bt.positions:
                end_bar = j
                break
        if cf_bt.positions:
            for p_rem in list(cf_bt.positions):
                cf_bt._close_qty(p_rem, close_arr[-1], p_rem["qty"], "EOD", ts_arr[-1])

        cf_pnl = sum(float(t["pnl"]) for t in cf_bt.trades)
        cf_exit_types = "+".join(t["exit_type"] for t in cf_bt.trades)
        cf_exit_time = pd.Timestamp(cf_bt.trades[-1]["exit_time"]) if cf_bt.trades else ev["ts"]
        act_pnl = float(act_tr["pnl"])
        rows.append({
            "cand_id": cfg["cand_id"],
            "period": ev["period"],
            "rev_time": ev["ts"],
            "entry_time": pd.Timestamp(act_tr["entry_time"]),
            "exit_reason": ev["exit_reason"],
            "was_runner": ev["was_runner"],
            "in_entry_win": ev["in_entry_win"],
            "trig_signal_level": ev["trig_signal_level"],
            "trig_5m_aligned": ev["trig_5m_aligned"],
            "qty": int(act_tr["qty"]),
            "direction": act_tr["direction"],
            "entry_price": float(act_tr["entry_price"]),
            "rev_exit_price": float(act_tr["exit_price"]),
            "actual_pnl": round(act_pnl, 2),
            "cf_pnl": round(cf_pnl, 2),
            "delta_hold_vs_rev": round(cf_pnl - act_pnl, 2),
            "hold_better": bool(cf_pnl > act_pnl),
            "cf_exit_types": cf_exit_types,
            "cf_exit_time": cf_exit_time,
            "bars_extended": int(end_bar - idx),
        })
    return rows


_W_DATASETS: Dict[float, Dict[str, pd.DataFrame]] = {}
_W_REP: Optional[Reporter] = None


def _init_worker(datasets: Dict[float, Dict[str, pd.DataFrame]]) -> None:
    global _W_DATASETS, _W_REP
    _W_DATASETS = datasets
    _W_REP = Reporter(output_dir=str(ROOT / "scratch"))


def _monthly_pnl_dict(trades: List[Dict[str, Any]]) -> Dict[str, float]:
    if not trades:
        return {}
    dt = pd.DataFrame(trades)
    dt["month"] = pd.to_datetime(dt["entry_time"]).dt.to_period("M").astype(str)
    return {str(k): float(v) for k, v in dt.groupby("month")["pnl"].sum().items()}


def _eval_track_cand(task: Tuple[str, Dict[str, Any], pd.DataFrame]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[Tuple[str, str, str], Dict[str, float]]]:
    track, cfg, hold_ref = task
    cid = cfg["cand_id"]
    ds = _W_DATASETS[cfg["pb_atr_mult"]]
    rep = _W_REP
    var_list = VARIANTS if track == "csv_standard" else MAIN_VARIANTS

    v0_metrics: Dict[str, Dict[str, Any]] = {}
    s_rows: List[Dict[str, Any]] = []
    e_rows: List[Dict[str, Any]] = []
    c_rows: List[Dict[str, Any]] = []
    m_cache: Dict[Tuple[str, str, str], Dict[str, float]] = {}

    for var in var_list:
        per_res: Dict[str, Dict[str, Any]] = {}
        per_trades: Dict[str, List[Dict[str, Any]]] = {}
        for per_name in ("H1_2025", "H2_2025", "IS_2025", "H1_2026", "ALL_18M", "HOLDOUT", "ALL_22M"):
            rec_ev = (var == "V0" and per_name in ("H1_2025", "H2_2025", "H1_2026", "HOLDOUT"))
            m_o, tr_o, evs = run_cfg(ds[per_name], cfg, track, var, rep, "ohlc", record_reverse_events=rec_ev)
            m_r, _, _ = run_cfg(ds[per_name], cfg, track, var, rep, "reverse_ohlc", record_reverse_events=False)
            per_res[per_name] = {"ohlc": m_o, "rev": m_r}
            per_trades[per_name] = tr_o

            if rec_ev and evs:
                for ev in evs:
                    ev["period"] = per_name
                cf_rows = simulate_counterfactual(ds[per_name], cfg, evs)
                for r in cf_rows:
                    r["track"] = track
                c_rows.extend(cf_rows)

            if per_name in ("IS_2025", "H1_2026", "HOLDOUT", "ALL_22M") and tr_o:
                df_tr = pd.DataFrame(tr_o)
                grp = df_tr.groupby("exit_type").agg(legs=("qty", "count"), lots=("qty", "sum"), pnl=("pnl", "sum")).reset_index()
                for _, gr in grp.iterrows():
                    e_rows.append({
                        "track": track, "cand_id": cid, "variant": var, "period": per_name,
                        "exit_type": gr["exit_type"], "legs": int(gr["legs"]),
                        "lots": int(gr["lots"]), "pnl": round(float(gr["pnl"]), 2),
                    })

        if var == "V0":
            v0_metrics = per_res

        if track == "csv_standard" and var in ("V0", "MASKED"):
            rm_ref = "standard" if var == "V0" else "masked"
            ref_row = hold_ref[(hold_ref["cand_id"] == cid) & (hold_ref["rule_mode"] == rm_ref)]
            if not ref_row.empty:
                rr = ref_row.iloc[0]
                assert abs(per_res["IS_2025"]["ohlc"]["net_profit"] - rr["IS_25_ohlc"]) < 1.0, (cid, var, "IS_25")
                assert abs(per_res["H1_2026"]["ohlc"]["net_profit"] - rr["H1_26_ohlc"]) < 1.0, (cid, var, "H1_26")
                assert abs(per_res["HOLDOUT"]["ohlc"]["net_profit"] - rr["HOLD_ohlc"]) < 1.0, (cid, var, "HOLD")
                assert abs(per_res["ALL_22M"]["ohlc"]["net_profit"] - rr["ALL22_ohlc"]) < 1.0, (cid, var, "ALL22")

        if var in ("V0", "V1", "V2", "V4", "V5"):
            m_cache[(track, cid, var)] = _monthly_pnl_dict(per_trades["ALL_22M"])

        is_delta = per_res["IS_2025"]["ohlc"]["net_profit"] - v0_metrics["IS_2025"]["ohlc"]["net_profit"]
        h1_26_delta = per_res["H1_2026"]["ohlc"]["net_profit"] - v0_metrics["H1_2026"]["ohlc"]["net_profit"]
        hold_delta = per_res["HOLDOUT"]["ohlc"]["net_profit"] - v0_metrics["HOLDOUT"]["ohlc"]["net_profit"]
        mdd_not_worse = (
            per_res["IS_2025"]["ohlc"]["max_drawdown_pct"] <= v0_metrics["IS_2025"]["ohlc"]["max_drawdown_pct"] + 1e-6
            and per_res["H1_2026"]["ohlc"]["max_drawdown_pct"] <= v0_metrics["H1_2026"]["ohlc"]["max_drawdown_pct"] + 1e-6
            and per_res["ALL_18M"]["ohlc"]["max_drawdown_pct"] <= v0_metrics["ALL_18M"]["ohlc"]["max_drawdown_pct"] + 1e-6
        )
        pre_rule_pass = bool(is_delta > 0 and h1_26_delta > 0 and mdd_not_worse)

        if var in MAIN_VARIANTS or var == "MASKED":
            st_18 = stats_bundle(per_trades["ALL_18M"], 5000)
            st_22 = stats_bundle(per_trades["ALL_22M"], 5000)
        else:
            st_18 = {"iid_low": np.nan, "iid_high": np.nan, "blk10_low": np.nan, "blk10_high": np.nan, "mcpt_p": np.nan}
            st_22 = {"iid_low": np.nan, "iid_high": np.nan, "blk10_low": np.nan, "blk10_high": np.nan, "mcpt_p": np.nan}

        s_rows.append({
            "track": track,
            "cand_id": cid,
            "role": cfg["role"],
            "variant": var,
            "H1_25_pnl": per_res["H1_2025"]["ohlc"]["net_profit"],
            "H1_25_mdd": per_res["H1_2025"]["ohlc"]["max_drawdown_pct"],
            "H2_25_pnl": per_res["H2_2025"]["ohlc"]["net_profit"],
            "H2_25_mdd": per_res["H2_2025"]["ohlc"]["max_drawdown_pct"],
            "IS_25_pnl": per_res["IS_2025"]["ohlc"]["net_profit"],
            "IS_25_rev": per_res["IS_2025"]["rev"]["net_profit"],
            "IS_25_mdd": per_res["IS_2025"]["ohlc"]["max_drawdown_pct"],
            "IS_25_delta": round(is_delta, 1),
            "H1_26_pnl": per_res["H1_2026"]["ohlc"]["net_profit"],
            "H1_26_rev": per_res["H1_2026"]["rev"]["net_profit"],
            "H1_26_mdd": per_res["H1_2026"]["ohlc"]["max_drawdown_pct"],
            "H1_26_delta": round(h1_26_delta, 1),
            "ALL18_pnl": per_res["ALL_18M"]["ohlc"]["net_profit"],
            "ALL18_mdd": per_res["ALL_18M"]["ohlc"]["max_drawdown_pct"],
            "ALL18_pf": per_res["ALL_18M"]["ohlc"]["profit_factor"],
            "ALL18_mcpt_p": st_18["mcpt_p"],
            "ALL18_iid_low": st_18["iid_low"],
            "ALL18_iid_high": st_18["iid_high"],
            "HOLD_pnl": per_res["HOLDOUT"]["ohlc"]["net_profit"],
            "HOLD_rev": per_res["HOLDOUT"]["rev"]["net_profit"],
            "HOLD_mdd": per_res["HOLDOUT"]["ohlc"]["max_drawdown_pct"],
            "HOLD_delta": round(hold_delta, 1),
            "ALL22_pnl": per_res["ALL_22M"]["ohlc"]["net_profit"],
            "ALL22_rev": per_res["ALL_22M"]["rev"]["net_profit"],
            "ALL22_trades": per_res["ALL_22M"]["ohlc"]["total_trades"],
            "ALL22_wr": per_res["ALL_22M"]["ohlc"]["win_rate"],
            "ALL22_pf": per_res["ALL_22M"]["ohlc"]["profit_factor"],
            "ALL22_mdd": per_res["ALL_22M"]["ohlc"]["max_drawdown_pct"],
            "ALL22_iid_low": st_22["iid_low"],
            "ALL22_iid_high": st_22["iid_high"],
            "ALL22_blk10_low": st_22["blk10_low"],
            "ALL22_blk10_high": st_22["blk10_high"],
            "ALL22_mcpt_p": st_22["mcpt_p"],
            "bonf5_18m_pass": bool(not np.isnan(st_18["mcpt_p"]) and st_18["mcpt_p"] < 0.01),
            "bonf5_22m_pass": bool(not np.isnan(st_22["mcpt_p"]) and st_22["mcpt_p"] < 0.01),
            "pre_rule_pass": pre_rule_pass,
        })
    print(f"  [DONE] {track} / {cid} ({len(var_list)} variants)", flush=True)
    return s_rows, e_rows, c_rows, m_cache


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"Loading {DATA_22M_CSV.name} ...")
    df_raw = pd.read_csv(DATA_22M_CSV, parse_dates=["ts"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df_norm = normalize_1m_timestamps(df_raw)
    df_5m_base = resample_to_5m(df_norm)

    datasets: Dict[float, Dict[str, pd.DataFrame]] = {}
    df_5m_by_pb: Dict[float, pd.DataFrame] = {}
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
        df_5m_by_pb[pb] = df_5m_proc
        df_1m_proc = det.process_1m_signals(df_norm, df_5m_proc)
        datasets[pb] = {
            "H1_2025": df_1m_proc[df_1m_proc["ts"] < H1_25_END].reset_index(drop=True),
            "H2_2025": df_1m_proc[(df_1m_proc["ts"] >= H1_25_END) & (df_1m_proc["ts"] < IS_END)].reset_index(drop=True),
            "IS_2025": df_1m_proc[df_1m_proc["ts"] < IS_END].reset_index(drop=True),
            "H1_2026": df_1m_proc[(df_1m_proc["ts"] >= IS_END) & (df_1m_proc["ts"] < HOLDOUT_START)].reset_index(drop=True),
            "ALL_18M": df_1m_proc[df_1m_proc["ts"] < HOLDOUT_START].reset_index(drop=True),
            "HOLDOUT": df_1m_proc[df_1m_proc["ts"] >= HOLDOUT_START].reset_index(drop=True),
            "ALL_22M": df_1m_proc,
        }

    cands = build_candidates()
    hold_ref = pd.read_csv(HOLDOUT_STATS_CSV)

    tasks = [(track, cfg, hold_ref) for track in ("csv_standard", "raw_standard") for cfg in cands]
    n_workers = min(len(tasks), max(4, (os.cpu_count() or 8) - 2))
    print(f"\n=== Running {len(tasks)} candidate-track tasks across {n_workers} workers ===")

    summary_rows: List[Dict[str, Any]] = []
    exit_rows: List[Dict[str, Any]] = []
    cf_all_rows: List[Dict[str, Any]] = []
    monthly_cache: Dict[Tuple[str, str, str], Dict[str, float]] = {}

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(datasets,)) as pool:
        futs = [pool.submit(_eval_track_cand, tk) for tk in tasks]
        for fut in as_completed(futs):
            sr, er, cr, mc = fut.result()
            summary_rows.extend(sr)
            exit_rows.extend(er)
            cf_all_rows.extend(cr)
            monthly_cache.update(mc)

    cand_order = {c["cand_id"]: idx for idx, c in enumerate(cands)}
    var_order = {v: idx for idx, v in enumerate(VARIANTS)}
    summary_rows.sort(key=lambda r: (0 if r["track"] == "csv_standard" else 1, cand_order[r["cand_id"]], var_order[r["variant"]]))

    df_sum = pd.DataFrame(summary_rows)
    df_exits = pd.DataFrame(exit_rows)
    df_cf = pd.DataFrame(cf_all_rows)

    # Verify control invariant: V4 must equal V0 on single-TP controls (CAND_9, CAND_15)
    for trk in ("csv_standard", "raw_standard"):
        for ctrl in ("CAND_9", "CAND_15"):
            r_v0 = df_sum[(df_sum["track"] == trk) & (df_sum["cand_id"] == ctrl) & (df_sum["variant"] == "V0")].iloc[0]
            r_v4 = df_sum[(df_sum["track"] == trk) & (df_sum["cand_id"] == ctrl) & (df_sum["variant"] == "V4")].iloc[0]
            assert abs(r_v0["ALL22_pnl"] - r_v4["ALL22_pnl"]) < 1e-6, f"Control V4 side effect on {trk} {ctrl}"

    print("[ASSERT PASS] Track A V0 & MASKED match holdout_statistical_results.csv exactly, and V4 has zero side effects on single-TP controls!")

    # Monthly attribution on ALL_22M vs Market Volatility using cached ALL_22M monthly dicts
    df_1m_base = df_norm.copy()
    df_1m_base["month"] = df_1m_base["ts"].dt.to_period("M").astype(str)
    df_1m_base["date"] = df_1m_base["ts"].dt.date
    daily = df_1m_base.groupby(["month", "date"]).agg(d_high=("high", "max"), d_low=("low", "min")).reset_index()
    daily["d_range"] = daily["d_high"] - daily["d_low"]

    df_5m_m = df_5m_by_pb[1.0].copy()
    df_5m_m["month"] = df_5m_m["ts"].dt.to_period("M").astype(str)
    hm_5m = df_5m_m["ts"].dt.hour * 60 + df_5m_m["ts"].dt.minute
    df_5m_m["is_day"] = (hm_5m >= 525) & (hm_5m <= 825)

    m_feats = []
    for m_str, g in df_1m_base.groupby("month"):
        d_sub = daily[daily["month"] == m_str]
        g5 = df_5m_m[df_5m_m["month"] == m_str]
        m_open = float(g["open"].iloc[0])
        m_close = float(g["close"].iloc[-1])
        sum_range = float(d_sub["d_range"].sum())
        m_feats.append({
            "month": m_str,
            "avg_daily_range_pts": round(float(d_sub["d_range"].mean()), 1),
            "avg_daily_range_pct": round(float((d_sub["d_range"] / g["close"].mean()).mean() * 100.0), 2),
            "atr5m_mean": round(float(g5["atr_5m"].mean()), 2),
            "atr5m_day": round(float(g5[g5["is_day"]]["atr_5m"].mean()), 2),
            "atr5m_night": round(float(g5[~g5["is_day"]]["atr_5m"].mean()), 2),
            "trend_eff": round(abs(m_close - m_open) / sum_range, 3) if sum_range > 0 else 0.0,
            "month_ret_pts": round(m_close - m_open, 1),
        })
    df_mfeat = pd.DataFrame(m_feats)

    m_rows = []
    for track, cid in [("csv_standard", "CAND_8"), ("csv_standard", "CAND_11"), ("csv_standard", "CAND_7"), ("raw_standard", "CAND_8"), ("raw_standard", "CAND_11")]:
        for _, mf in df_mfeat.iterrows():
            m = mf["month"]
            v0p = float(monthly_cache.get((track, cid, "V0"), {}).get(m, 0.0))
            v1p = float(monthly_cache.get((track, cid, "V1"), {}).get(m, 0.0))
            v2p = float(monthly_cache.get((track, cid, "V2"), {}).get(m, 0.0))
            v4p = float(monthly_cache.get((track, cid, "V4"), {}).get(m, 0.0))
            v5p = float(monthly_cache.get((track, cid, "V5"), {}).get(m, 0.0))
            m_rows.append({
                "track": track, "cand_id": cid, **mf.to_dict(),
                "V0_pnl": round(v0p, 1), "V1_pnl": round(v1p, 1), "V2_pnl": round(v2p, 1),
                "V4_pnl": round(v4p, 1), "V5_pnl": round(v5p, 1),
                "d_V1_minus_V0": round(v1p - v0p, 1),
                "d_V2_minus_V0": round(v2p - v0p, 1),
                "d_V4_minus_V0": round(v4p - v0p, 1),
                "d_V5_minus_V0": round(v5p - v0p, 1),
            })
    df_monthly = pd.DataFrame(m_rows)

    df_sum.to_csv(OUT_SUMMARY_CSV, index=False)
    df_exits.to_csv(OUT_EXITS_CSV, index=False)
    df_cf.to_csv(OUT_CF_CSV, index=False)
    df_monthly.to_csv(OUT_MONTHLY_CSV, index=False)

    # Print key findings
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)

    print("\n=== 1. Track A (csv_standard) Main Matrix V0-V5 + V1_NO_PEND + MASKED ===")
    cols_p = ["cand_id", "variant", "H1_25_pnl", "H2_25_pnl", "IS_25_pnl", "IS_25_mdd", "H1_26_pnl", "H1_26_mdd", "ALL18_pnl", "ALL18_mdd", "HOLD_pnl", "ALL22_pnl", "ALL22_mdd", "ALL22_mcpt_p", "pre_rule_pass"]
    print(df_sum[df_sum["track"] == "csv_standard"][cols_p].to_string(index=False))

    print("\n=== 2. Track B (raw_standard, full LiveMonitor fidelity incl. 1★ Sweep reverse) ===")
    print(df_sum[df_sum["track"] == "raw_standard"][cols_p].to_string(index=False))

    print("\n=== 3. Exit-Type Breakdown on ALL_22M for CAND_8 & CAND_11 ===")
    ex_sub = df_exits[(df_exits["period"] == "ALL_22M") & (df_exits["cand_id"].isin(["CAND_8", "CAND_11"])) & (df_exits["variant"].isin(["V0", "V1", "V2", "V3", "V4", "MASKED"]))]
    print(ex_sub.to_string(index=False))

    print("\n=== 4. Counterfactual Summary (Track A V0 & Track B V0_raw) for Runner Targets (CAND_7,8,11) ===")
    cf_targets = df_cf[df_cf["cand_id"].isin(["CAND_7", "CAND_8", "CAND_11"])]
    print("\n--- By Track, Exit Reason, Window (09:00-11:00 vs Outside), Trigger Star ---")
    cf_grp = cf_targets.groupby(["track", "exit_reason", "in_entry_win", "trig_signal_level"]).agg(
        legs=("delta_hold_vs_rev", "count"),
        actual_pnl=("actual_pnl", "sum"),
        cf_pnl=("cf_pnl", "sum"),
        delta_sum=("delta_hold_vs_rev", "sum"),
        hold_win_pct=("hold_better", lambda s: round(float(s.mean() * 100.0), 1)),
    ).reset_index()
    print(cf_grp.to_string(index=False))

    print("\n--- By Track, Cand, Period, Exit Reason ---")
    cf_per = cf_targets.groupby(["track", "cand_id", "period", "exit_reason"]).agg(
        legs=("delta_hold_vs_rev", "count"),
        actual_pnl=("actual_pnl", "sum"),
        cf_pnl=("cf_pnl", "sum"),
        delta_sum=("delta_hold_vs_rev", "sum"),
        hold_win_pct=("hold_better", lambda s: round(float(s.mean() * 100.0), 1)),
    ).reset_index()
    print(cf_per.to_string(index=False))

    print("\n=== 5. Monthly Regime & Volatility Correlation (CAND_8 Track A & Track B) ===")
    for trk in ("csv_standard", "raw_standard"):
        sub_m = df_monthly[(df_monthly["track"] == trk) & (df_monthly["cand_id"] == "CAND_8")]
        print(f"\n--- CAND_8 ({trk}) Monthly d_V1_minus_V0 vs Volatility ---")
        print(sub_m[["month", "avg_daily_range_pts", "atr5m_mean", "trend_eff", "V0_pnl", "V1_pnl", "d_V1_minus_V0", "d_V2_minus_V0", "d_V4_minus_V0"]].to_string(index=False))
        for feat in ("avg_daily_range_pts", "atr5m_mean", "atr5m_night", "trend_eff"):
            p_corr = sub_m[feat].corr(sub_m["d_V1_minus_V0"], method="pearson")
            s_corr = sub_m[feat].corr(sub_m["d_V1_minus_V0"], method="spearman")
            print(f"  corr({feat}, d_V1_minus_V0): pearson={p_corr:+.3f}, spearman={s_corr:+.3f}")

    print(f"\nCompleted all ablation runs in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
