# -*- coding: utf-8 -*-
"""Download 2026-07-01 ~ 2026-11-26 TXFR1 1M K-bars via ShioajiDataProvider and merge 22M cache."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc_trader.config import SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, SHIOAJI_SIMULATION
from smc_trader.data_provider import ShioajiDataProvider, normalize_1m_timestamps, resample_to_5m

OLD_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-07-02.csv"
NEW_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2026-07-01_2026-11-26.csv"
MERGED_CSV = ROOT / "data_cache" / "shioaji_TXFR1_2025-01-01_2026-11-26.csv"


def download_jul_nov() -> pd.DataFrame:
    provider = ShioajiDataProvider(
        api_key=SHIOAJI_API_KEY,
        secret_key=SHIOAJI_SECRET_KEY,
        simulation=SHIOAJI_SIMULATION,
    )
    try:
        df = provider.get_1m_data("2026-07-01", "2026-11-26", symbol="TXFR1")
        print(f"Downloaded rows={len(df)}, ts_min={df['ts'].min()}, ts_max={df['ts'].max()}")
        return df
    finally:
        if getattr(provider, "api", None) is not None:
            try:
                provider.api.logout()
                print("Shioaji API logged out.")
            except Exception as exc:
                print(f"Logout warning: {exc}")


def merge_and_verify() -> None:
    df1 = normalize_1m_timestamps(pd.read_csv(OLD_CSV))
    df2 = normalize_1m_timestamps(pd.read_csv(NEW_CSV))
    df1["ts"] = pd.to_datetime(df1["ts"])
    df2["ts"] = pd.to_datetime(df2["ts"])

    for name, d in [("old_norm", df1), ("new_norm", df2)]:
        t = d["ts"].dt.time
        c1345 = int((t == pd.Timestamp("13:45").time()).sum())
        c0500 = int((t == pd.Timestamp("05:00").time()).sum())
        c0845 = int((t == pd.Timestamp("08:45").time()).sum())
        c1500 = int((t == pd.Timestamp("15:00").time()).sum())
        print(
            f"{name}: rows={len(d)}, min={d['ts'].min()}, max={d['ts'].max()}, "
            f"dups={int(d['ts'].duplicated().sum())}, 13:45={c1345}, 05:00={c0500}, "
            f"08:45={c0845}, 15:00={c1500}"
        )

    ov = pd.merge(df1, df2, on="ts", suffixes=("_1", "_2"))
    max_diff = float((ov["close_1"] - ov["close_2"]).abs().max()) if not ov.empty else 0.0
    print(f"overlap_rows={len(ov)}, max_close_diff={max_diff}")

    merged = pd.concat([df1, df2], ignore_index=True)
    merged = merged.drop_duplicates(subset=["ts"], keep="first").sort_values("ts").reset_index(drop=True)
    merged.to_csv(MERGED_CSV, index=False)

    t = merged["ts"].dt.time
    df5 = resample_to_5m(merged)
    t5 = df5["ts"].dt.time
    print(
        f"merged: rows={len(merged)}, min={merged['ts'].min()}, max={merged['ts'].max()}, "
        f"dups={int(merged['ts'].duplicated().sum())}, "
        f"1m_1345={int((t == pd.Timestamp('13:45').time()).sum())}, "
        f"1m_0500={int((t == pd.Timestamp('05:00').time()).sum())}, "
        f"5m_rows={len(df5)}, "
        f"5m_1345={int((t5 == pd.Timestamp('13:45').time()).sum())}, "
        f"5m_0500={int((t5 == pd.Timestamp('05:00').time()).sum())}"
    )

    # Check monthly bar counts for Jul-Nov 2026 and settlement roll dates (07-15, 08-19, 09-16, 10-21, 11-18)
    jul_nov = merged[merged["ts"] >= pd.Timestamp("2026-07-01")]
    monthly = jul_nov.groupby(jul_nov["ts"].dt.to_period("M")).size().to_dict()
    print("Jul-Nov 2026 monthly 1m bars:", {str(k): int(v) for k, v in monthly.items()})
    for dstr in ["2026-07-15", "2026-08-19", "2026-09-16", "2026-10-21", "2026-11-18"]:
        day = merged[merged["ts"].dt.strftime("%Y-%m-%d") == dstr]
        day5 = df5[df5["ts"].dt.strftime("%Y-%m-%d") == dstr]
        print(f"settlement {dstr}: 1m={len(day)} ({day['ts'].min()}~{day['ts'].max()}), 5m={len(day5)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if not args.merge_only:
        download_jul_nov()
    merge_and_verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
