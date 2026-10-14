"""Controlled sensitivity audit: execution and risk switches on cached 1m bars.

Writes only runtime_gap_audit_summary.csv beside this script. Each scenario uses
the same prepared signals and configured transaction costs.
"""
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# This read-only analysis does not log in to the broker. Minimal import stubs
# allow the detector/data resampler to load where optional runtime packages
# (python-dotenv and Shioaji) are not installed.
dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda *args, **kwargs: False
sys.modules.setdefault("dotenv", dotenv_stub)
sys.modules.setdefault("shioaji", types.ModuleType("shioaji"))

from smc_trader.config import (  # noqa: E402
    ATR_MULT, COMMISSION_FEE, FUTURES_POINT_VALUE, MAX_SL_POINTS,
    SWING_WINDOW_1M, SWING_WINDOW_5M, VOLUME_MA_PERIOD, VOLUME_MULT,
)
from smc_trader.data_provider import resample_to_5m  # noqa: E402
from smc_trader.smc_detector import SMCDetector  # noqa: E402
from smc_trader.backtester import Backtester  # noqa: E402

DATA = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-07-02.csv"
OUT = ROOT / "scratch" / "runtime_gap_audit_summary_sessionfix.csv"


def metrics(bt, trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return {"pnl": 0.0, "legs": 0, "campaigns": 0, "wr_campaign": 0.0,
                "pf": 0.0, "max_dd_pct": 0.0, "max_loss_leg": 0.0}
    campaign = t.groupby(["entry_time", "direction", "entry_price"], dropna=False)["pnl"].sum()
    wins, losses = campaign[campaign > 0], campaign[campaign < 0]
    gp, gl = float(wins.sum()), float(abs(losses.sum()))
    peak, mdd = bt.initial_capital, 0.0
    for bal in t["balance_after"].to_numpy():
        peak = max(peak, float(bal))
        if peak > 0:
            mdd = max(mdd, (peak - float(bal)) / peak)
    return {
        "pnl": float(t.pnl.sum()), "legs": len(t), "campaigns": len(campaign),
        "wr_campaign": float((campaign > 0).mean()),
        "pf": gp / gl if gl else float("inf"), "max_dd_pct": mdd * 100,
        "max_loss_leg": float(t.pnl.min()),
    }


def run(df, scenario):
    cfg = dict(
        initial_capital=1_000_000.0, point_value=FUTURES_POINT_VALUE,
        slippage=2.0, commission=COMMISSION_FEE, max_sl_points=MAX_SL_POINTS,
        time_filter=scenario["time_filter"], entry_mode=scenario["entry_mode"],
        sl_mode=scenario.get("sl_mode", "single"),
        tp_mode=scenario.get("tp_mode", "two_stage"),
        isq_mode=scenario["isq_mode"],
        add_on_mode=scenario.get("add_on_mode", True),
    )
    bt = Backtester(**cfg)
    if scenario["tp1_rr"] != 2.0 and scenario.get("tp_mode", "two_stage") == "two_stage":
        original = bt._build_signal_order
        def build(*args, **kwargs):
            order = original(*args, **kwargs)
            risk = abs(order["limit_p"] - order["sl1"])
            sign = 1 if order["direction"] == "LONG" else -1
            order["tp1"] = order["limit_p"] + sign * risk * scenario["tp1_rr"]
            return order
        bt._build_signal_order = build
    trades, _ = bt.run(df)
    return metrics(bt, trades), trades


def main():
    raw = pd.read_csv(DATA, parse_dates=["ts"])
    raw = raw.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    prepared_by_atr = {}
    for atr_mult in sorted({ATR_MULT, 1.0}):
        detector = SMCDetector(
            swing_window_5m=SWING_WINDOW_5M, swing_window_1m=SWING_WINDOW_1M,
            volume_ma_period=VOLUME_MA_PERIOD, volume_mult=VOLUME_MULT,
            atr_mult=atr_mult,
        )
        f5 = detector.process_5m_structure(resample_to_5m(raw))
        prepared_by_atr[atr_mult] = detector.process_1m_signals(raw, f5)
    prepared = prepared_by_atr[ATR_MULT]
    print(f"DATA rows={len(prepared)} start={prepared.ts.min()} end={prepared.ts.max()} unique_ts={prepared.ts.is_unique}")
    print(f"COSTS point_value={FUTURES_POINT_VALUE} slip_per_side=2 commission_per_side={COMMISSION_FEE}; sl_mode=single; addon=on")

    scenarios = [
        {"name":"live_like_MKT_all_day_no_ISQ_TP1_3R", "time_filter":False, "entry_mode":"market", "isq_mode":False, "tp1_rr":3.0},
        {"name":"MKT_09_11_no_ISQ_TP1_3R", "time_filter":True, "entry_mode":"market", "isq_mode":False, "tp1_rr":3.0},
        {"name":"MKT_all_day_ISQ_TP1_3R", "time_filter":False, "entry_mode":"market", "isq_mode":True, "tp1_rr":3.0},
        {"name":"MKT_09_11_ISQ_TP1_3R", "time_filter":True, "entry_mode":"market", "isq_mode":True, "tp1_rr":3.0},
        {"name":"LIMIT_09_11_ISQ_TP1_3R", "time_filter":True, "entry_mode":"limit", "isq_mode":True, "tp1_rr":3.0},
        {"name":"LIMIT_09_11_ISQ_TP1_2R", "time_filter":True, "entry_mode":"limit", "isq_mode":True, "tp1_rr":2.0},
        {"name":"scratch_top1_4p8R_all_day_ATR1.0", "time_filter":False, "entry_mode":"market", "isq_mode":False, "tp1_rr":2.0, "sl_mode":"two_stage", "tp_mode":"single", "add_on_mode":False, "detector_atr":1.0},
        {"name":"scratch_top1_same_but_live_SL_TP_addon", "time_filter":False, "entry_mode":"market", "isq_mode":False, "tp1_rr":3.0, "sl_mode":"single", "tp_mode":"two_stage", "add_on_mode":True},
        {"name":"scratch_top1_09_11", "time_filter":True, "entry_mode":"market", "isq_mode":False, "tp1_rr":2.0, "sl_mode":"two_stage", "tp_mode":"single", "add_on_mode":False},
    ]
    periods = [
        ("all", "2025-02-01", "2026-07-03"),
        ("2025_Feb_Dec", "2025-02-01", "2026-01-01"),
        ("2026_Jan_Apr", "2026-01-01", "2026-05-01"),
        ("2026_May_Jul02", "2026-05-01", "2026-07-03"),
    ]
    rows = []
    for pname, start, end in periods:
        sample = prepared[(prepared.ts >= start) & (prepared.ts < end)].reset_index(drop=True)
        for s in scenarios:
            scenario_df = prepared_by_atr.get(s.get("detector_atr", ATR_MULT), prepared)
            sample = scenario_df[(scenario_df.ts >= start) & (scenario_df.ts < end)].reset_index(drop=True)
            m, trades = run(sample, s)
            row = {"period":pname, "start":start, "end_exclusive":end,
                   "bars":len(sample), **s, **m}
            rows.append(row)
            print(" | ".join([pname, s["name"], f"bars={len(sample)}", f"legs={m['legs']}",
                              f"campaigns={m['campaigns']}", f"net={m['pnl']:+.0f}",
                              f"PF={m['pf']:.3f}", f"WR={m['wr_campaign']:.3f}",
                              f"MDD={m['max_dd_pct']:.2f}%", f"worst_leg={m['max_loss_leg']:.0f}"]))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()
