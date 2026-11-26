import sys
import os
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smc_trader.config import (
    DEFAULT_ADD_ON_MODE,
    DEFAULT_ENTRY_MODE,
    DEFAULT_ISQ_MODE,
    DEFAULT_RR,
    DEFAULT_SL_MODE,
    DEFAULT_TP_MODE,
    MAX_PENDING_BARS,
    MAX_SL_POINTS,
    MIN_SIGNAL_LEVEL,
    SHIOAJI_API_KEY,
    SHIOAJI_SECRET_KEY,
    TP1_RR,
)

# [IMPORTANT] 先解析 args，並在 import monitor 前設定 SMC_LOG_MODE，
# 因為 monitor.py 在模組載入時就會呼叫 get_logger() 決定 log 檔名。
# 這樣不同模式 (mock / shioaji) 會寫到不同 log 檔，避免同時執行時錯亂。
parser = argparse.ArgumentParser(description="SMC+SNR 台指期即時監控監測系統")
parser.add_argument("--mode", type=str, choices=["mock", "shioaji"], default="mock",
                    help="監控模式: mock (模擬實時 Tick) 或 shioaji (真實行情訂閱)")
parser.add_argument("--api-key", type=str, default=SHIOAJI_API_KEY,
                    help="Shioaji API Key")
parser.add_argument("--secret-key", type=str, default=SHIOAJI_SECRET_KEY,
                    help="Shioaji Secret Key")
parser.add_argument("--entry-mode", type=str, choices=["limit", "market"], default=DEFAULT_ENTRY_MODE,
                    help="進場委託模式: limit (OB 限價單) 或 market (市價單)")
parser.add_argument("--sl-mode", type=str, choices=["single", "two_stage"], default=DEFAULT_SL_MODE,
                    help="止損模式: single (單一止損) 或 two_stage (兩階段止損，預設對齊方案 B)")
parser.add_argument("--tp-mode", type=str, choices=["single", "two_stage"], default=DEFAULT_TP_MODE,
                    help="停利模式: single (單一停利，預設對齊方案 B) 或 two_stage (兩階段停利)")
parser.add_argument("--rr", type=float, default=DEFAULT_RR,
                    help=f"主要風險報酬比 (預設對齊方案 B DEFAULT_RR={DEFAULT_RR})")
parser.add_argument("--tp1-rr", type=float, default=TP1_RR,
                    help=f"第一階段停利風險報酬比 (預設 TP1_RR={TP1_RR})")
parser.add_argument("--min-signal-level", type=int, default=MIN_SIGNAL_LEVEL,
                    help=f"最低進場訊號星級 (1=Sweep, 2=MSS, 3=CISD，預設 {MIN_SIGNAL_LEVEL})")
parser.add_argument("--isq", action=argparse.BooleanOptionalAction, default=DEFAULT_ISQ_MODE,
                    help=f"是否啟用當沖強制平倉 (--isq / --no-isq，預設 {DEFAULT_ISQ_MODE})")
parser.add_argument("--add-on", action=argparse.BooleanOptionalAction, default=DEFAULT_ADD_ON_MODE,
                    help=f"是否啟用同向加碼 (--add-on / --no-add-on，預設 {DEFAULT_ADD_ON_MODE})")

args = parser.parse_args()
os.environ["SMC_LOG_MODE"] = args.mode

from smc_trader.monitor import LiveMonitor
from smc_trader.logger import get_logger, log_separator

logger = get_logger()


def main():
    logger.info(
        f"SMC 監控系統啟動 | mode={args.mode} | entry_mode={args.entry_mode} | "
        f"sl_mode={args.sl_mode} | tp_mode={args.tp_mode} | rr={args.rr} | tp1_rr={args.tp1_rr} | "
        f"min_signal_level={args.min_signal_level} | isq={args.isq} | add_on={args.add_on} | "
        f"log檔: {os.environ.get('SMC_LOG_MODE')}"
    )
    log_separator()

    mode = args.mode
    if mode == "shioaji" and (not args.api_key or not args.secret_key):
        logger.error("未設定 Shioaji API Key 或 Secret Key，拒絕切換為 mock 模式，請補齊憑證後重試。")
        sys.exit(1)

    monitor = LiveMonitor(
        mode=mode,
        api_key=args.api_key,
        secret_key=args.secret_key,
        entry_mode=args.entry_mode,
        sl_mode=args.sl_mode,
        tp_mode=args.tp_mode,
        isq_mode=args.isq,
        add_on_mode=args.add_on,
        default_rr=args.rr,
        tp1_rr=args.tp1_rr,
        min_signal_level=args.min_signal_level,
        max_pending_bars=MAX_PENDING_BARS,
        max_sl_points=MAX_SL_POINTS,
    )

    monitor.run()


if __name__ == "__main__":
    main()
