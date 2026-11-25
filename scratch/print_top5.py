import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from smc_trader.config import INITIAL_CAPITAL, DEFAULT_RR, MAX_SL_POINTS, SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

provider = ShioajiDataProvider(api_key='mock', secret_key='mock')
df_1m = provider.get_1m_data(start_date='2025-01-01', end_date='2026-07-02')
df_5m = resample_to_5m(df_1m)

def get_top_5(atr):
    detector = SMCDetector(atr_mult=atr)
    df_5m_processed = detector.process_5m_structure(df_5m)
    df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)
    bt = Backtester(addon_independent_legs=True, entry_mode='market', sl_mode='two_stage', tp_mode='single', add_on_mode=True)
    trades, _ = bt.run(df_1m_processed)
    top_5 = sorted(trades, key=lambda x: x['pnl'], reverse=True)[:5]
    for t in top_5:
        print(f"ATR {atr} | Entry: {t['entry_time']} | PnL: {t['pnl']}")

get_top_5(0.7)
get_top_5(1.2)
