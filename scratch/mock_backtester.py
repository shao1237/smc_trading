import sys
import os
import pandas as pd
import numpy as np
import datetime
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from smc_trader.config import DATA_CACHE_DIR, DEFAULT_RR, MAX_SL_POINTS
from smc_trader.monitor import LiveMonitor
from smc_trader.logger import get_logger
from smc_trader.smc_detector import SMCDetector
from smc_trader.data_provider import resample_to_5m

logger = get_logger()

def run_mock_backtest(params, label=""):
    print(f"\n{'='*80}")
    print(f"啟動實盤重播測試 (Tick Replay): {label}")
    print(f"參數設定: {params}")
    print(f"{'='*80}\n")
    
    cache_file = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
    df = pd.read_csv(cache_file)
    df['ts'] = pd.to_datetime(df['ts'])
    
    print("正在預先進行全域 SMC 結構運算 (加速 Tick Replay)...")
    detector = SMCDetector()
    df_5m = resample_to_5m(df)
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_proc = detector.process_1m_signals(df, df_5m_proc)
    
    proc_dict = {row['ts']: row for _, row in df_proc.iterrows()}

    with patch('smc_trader.monitor.LiveMonitor._init_history', return_value=None):
        monitor = LiveMonitor(**params)
    
    monitor.history_1m = []
    monitor.current_bar_1m = None
    initial_balance = monitor._get_balance()
    
    pending_mock_orders = []
    
    def fast_analyze_and_print_state(trigger_actions: bool = True):
        if not monitor.current_bar_1m: return
            
        ts = monitor.current_bar_1m['ts']
        row_proc = proc_dict.get(ts)
        if row_proc is None: return
            
        monitor._check_position_settlement(row_proc)
        monitor.current_trend = row_proc.get('trend_5m', 'NONE')
        
        nonlocal pending_mock_orders
        for o in pending_mock_orders:
            o['bars_pending'] += 1
        pending_mock_orders = [o for o in pending_mock_orders if o['bars_pending'] < 10]
        
        if monitor.time_filter:
            t = ts.time()
            if not (datetime.time(9, 0) <= t <= datetime.time(11, 0)): return
            
        is_volatile = row_proc.get('is_volatile', True)
        if not is_volatile: return
        
        signal_tg_name = ""
        signal_level = 0
        direction = ""
        
        sweep_high = row_proc.get('sweep_high', False)
        sweep_low = row_proc.get('sweep_low', False)
        mss_bull = row_proc.get('mss_bullish', False)
        mss_bear = row_proc.get('mss_bearish', False)
        cisd_bull = row_proc.get('cisd_bullish', False)
        cisd_bear = row_proc.get('cisd_bearish', False)
        
        is_trend_bull = monitor.current_trend == "BULLISH"
        is_trend_bear = monitor.current_trend == "BEARISH"
        
        if is_trend_bull and (mss_bull or cisd_bull or sweep_low):
            direction = "LONG"
            signal_level = 2 if (mss_bull or cisd_bull) else 1
            signal_tg_name = "多頭訊號"
        elif is_trend_bear and (mss_bear or cisd_bear or sweep_high):
            direction = "SHORT"
            signal_level = 2 if (mss_bear or cisd_bear) else 1
            signal_tg_name = "空頭訊號"
            
        if signal_level > 0:
            price = float(row_proc['close'])
            dt_str = ts.strftime('%Y-%m-%d %H:%M:%S')
            
            active_count = 1 if monitor.active_position is not None else 0
            is_reversal = False
            if active_count > 0:
                is_reversal = (direction != monitor.active_position['direction'])
                is_valid_addon = (monitor.add_on_mode and monitor.active_position['signal_level'] == 1 and signal_level == 2 and not is_reversal)
                
                if not is_reversal and not is_valid_addon:
                    return # 同向且不符合加碼，直接略過
            
            pending_mock_orders = [o for o in pending_mock_orders if o['direction'] == direction]
            
            if direction == "LONG":
                ob_low = row_proc.get('bullish_ob_low', np.nan)
                conf_sl = row_proc.get('confirmed_sl_1m', np.nan)
                leg_low = row_proc.get('leg_low_1m', np.nan)
                ob_high = row_proc.get('bullish_ob_high', np.nan)
                
                sl1_base = ob_low if pd.notna(ob_low) else (conf_sl if pd.notna(conf_sl) else price - 15.0)
                sl2_base = leg_low if pd.notna(leg_low) else sl1_base
                limit_p = ob_high if pd.notna(ob_high) else price
                
                if monitor.entry_mode == 'market': limit_p = price
                    
                dist1 = max(20.0, min(MAX_SL_POINTS, limit_p - sl1_base))
                dist2 = max(20.0, min(MAX_SL_POINTS, limit_p - sl2_base))
                sl1 = limit_p - dist1
                sl2 = min(sl1, limit_p - dist2)
                if monitor.sl_mode == 'single': sl2 = np.nan
                
                tp1 = limit_p + dist1 * 2.0
                tp2 = limit_p + dist1 * DEFAULT_RR
                
                if monitor.entry_mode == 'market' or is_reversal:
                    monitor._handle_signal_action("LONG", signal_level, signal_tg_name, limit_p, sl1, tp1, price, dt_str, monitor.current_trend, sl2_price=sl2)
                    if monitor.active_position: monitor.active_position['tp2'] = tp2
                else:
                    pending_mock_orders.append({
                        'direction': 'LONG', 'limit_p': limit_p, 'sl1': sl1, 'tp1': tp1, 'sl2': sl2, 'tp2': tp2,
                        'signal_level': signal_level, 'signal_tg_name': signal_tg_name, 'bars_pending': 0, 'dt_str': dt_str
                    })
                
            else:
                ob_high = row_proc.get('bearish_ob_high', np.nan)
                conf_sh = row_proc.get('confirmed_sh_1m', np.nan)
                leg_high = row_proc.get('leg_high_1m', np.nan)
                ob_low = row_proc.get('bearish_ob_low', np.nan)
                
                sl1_base = ob_high if pd.notna(ob_high) else (conf_sh if pd.notna(conf_sh) else price + 15.0)
                sl2_base = leg_high if pd.notna(leg_high) else sl1_base
                limit_p = ob_low if pd.notna(ob_low) else price
                
                if monitor.entry_mode == 'market': limit_p = price
                    
                dist1 = max(20.0, min(MAX_SL_POINTS, sl1_base - limit_p))
                dist2 = max(20.0, min(MAX_SL_POINTS, sl2_base - limit_p))
                sl1 = limit_p + dist1
                sl2 = max(sl1, limit_p + dist2)
                if monitor.sl_mode == 'single': sl2 = np.nan
                
                tp1 = limit_p - dist1 * 2.0
                tp2 = limit_p - dist1 * DEFAULT_RR
                
                if monitor.entry_mode == 'market' or is_reversal:
                    monitor._handle_signal_action("SHORT", signal_level, signal_tg_name, limit_p, sl1, tp1, price, dt_str, monitor.current_trend, sl2_price=sl2)
                    if monitor.active_position: monitor.active_position['tp2'] = tp2
                else:
                    pending_mock_orders.append({
                        'direction': 'SHORT', 'limit_p': limit_p, 'sl1': sl1, 'tp1': tp1, 'sl2': sl2, 'tp2': tp2,
                        'signal_level': signal_level, 'signal_tg_name': signal_tg_name, 'bars_pending': 0, 'dt_str': dt_str
                    })
                
    monitor._analyze_and_print_state = fast_analyze_and_print_state
    
    with patch('smc_trader.monitor.send_telegram_notification'), patch('builtins.print'):
        import logging
        for handler in logger.handlers: handler.setLevel(logging.WARNING)
        logger.setLevel(logging.WARNING)
        
        total_bars = len(df)
        sys.stdout.write(f"開始 Tick 重播 (共 {total_bars} 筆 K 線)...\n")
        
        for i, row in df.iterrows():
            if i % 10000 == 0:
                sys.stdout.write(f"\r進度: {i}/{total_bars} ({(i/total_bars)*100:.1f}%)")
                sys.stdout.flush()
                
            ts, o, h, l, c, vol = row['ts'], row['open'], row['high'], row['low'], row['close'], row['volume']
            
            ticks = [o, l, h, c] if c >= o else [o, h, l, c]
            tick_vol = max(1, vol // 4)
            
            for t_price in ticks:
                surviving_orders = []
                for order in pending_mock_orders:
                    filled = False
                    if order['direction'] == 'LONG' and t_price <= order['limit_p']:
                        filled = True
                    elif order['direction'] == 'SHORT' and t_price >= order['limit_p']:
                        filled = True
                        
                    if filled:
                        monitor._handle_signal_action(
                            order['direction'], order['signal_level'], order['signal_tg_name'],
                            order['limit_p'], order['sl1'], order['tp1'], t_price, order['dt_str'], monitor.current_trend, sl2_price=order['sl2']
                        )
                        if monitor.active_position:
                            monitor.active_position['tp2'] = order['tp2']
                    else:
                        surviving_orders.append(order)
                pending_mock_orders = surviving_orders
                
                monitor._process_new_tick(t_price, tick_vol, ts)
                
    final_balance = monitor._get_balance()
    net_profit = final_balance - initial_balance
    
    sys.stdout.write("\n\n")
    sys.stdout.write(f"【測試結果: {label}】\n")
    sys.stdout.write(f"初始餘額: {initial_balance:,.0f} NTD\n")
    sys.stdout.write(f"最終餘額: {final_balance:,.0f} NTD\n")
    sys.stdout.write(f"淨損益  : {net_profit:+,.0f} NTD\n")
    return net_profit

if __name__ == "__main__":
    params_1 = {
        'mode': 'mock', 'time_filter': False, 'entry_mode': 'limit', 'sl_mode': 'single',
        'tp_mode': 'two_stage', 'isq_mode': False, 'add_on_mode': True
    }
    run_mock_backtest(params_1, "策略1 (全時段+限價回踩+單一停損+二階敏銳停利+嚴格加碼)")
    
    params_2 = {
        'mode': 'mock', 'time_filter': False, 'entry_mode': 'market', 'sl_mode': 'two_stage',
        'tp_mode': 'single', 'isq_mode': False, 'add_on_mode': False
    }
    run_mock_backtest(params_2, "策略2 (全時段+市價進場+二階停損+單一停利4.8R+不加碼)")
