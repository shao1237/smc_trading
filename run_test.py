import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smc_trader.config import INITIAL_CAPITAL, DEFAULT_RR, MAX_SL_POINTS, SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT, ATR_MULT
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

def main():
    print("Loading data from cache...")
    provider = ShioajiDataProvider(api_key="mock", secret_key="mock")
    # This will load from cache file since it exists
    df_1m = provider.get_1m_data(start_date="2025-01-01", end_date="2026-07-02")
    if df_1m is None or df_1m.empty:
        print("Failed to load data")
        return

    print(f"Data loaded: {len(df_1m)} 1m bars")
    
    print("Resampling and detecting signals (this may take a few minutes)...")
    df_5m = resample_to_5m(df_1m)
    detector = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=VOLUME_MULT,
        atr_mult=ATR_MULT
    )
    df_5m_processed = detector.process_5m_structure(df_5m)
    df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)
    
    configs = [
        {"name": "Base (Default)", "max_sl2": None, "indep": False},
        {"name": "Plan A (Wider SL2=200)", "max_sl2": 200.0, "indep": False},
        {"name": "Plan B (Independent)", "max_sl2": None, "indep": True}
    ]

    for cfg in configs:
        print(f"\n{'='*40}")
        print(f"--- Running {cfg['name']} ---")
        bt = Backtester(
            initial_capital=INITIAL_CAPITAL,
            default_rr=DEFAULT_RR,
            max_sl_points=MAX_SL_POINTS,
            max_sl2_points=cfg['max_sl2'],
            addon_independent_legs=cfg['indep'],
            entry_mode='market',
            sl_mode='two_stage',
            tp_mode='single',
            add_on_mode=True
        )
        trades, df_res = bt.run(df_1m_processed)
        
        # basic stats
        win_trades = [t for t in trades if t['pnl'] > 0]
        total_pnl = sum(t['pnl'] for t in trades)
        
        print(f"Total Trades: {len(trades)}")
        if len(trades) > 0:
            print(f"Win Rate: {len(win_trades)/len(trades):.2%}")
        print(f"Total PnL: {total_pnl:,.0f} NTD")
        
        if len(trades) > 0:
            avg_win = sum(t['pnl'] for t in win_trades) / len(win_trades) if len(win_trades) > 0 else 0
            loss_trades = [t for t in trades if t['pnl'] <= 0]
            avg_loss = sum(t['pnl'] for t in loss_trades) / len(loss_trades) if len(loss_trades) > 0 else 0
            print(f"Avg Win: {avg_win:,.0f} NTD")
            print(f"Avg Loss: {avg_loss:,.0f} NTD")

if __name__ == '__main__':
    main()
