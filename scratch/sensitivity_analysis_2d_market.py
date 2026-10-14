import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# 設定專案根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import DATA_CACHE_DIR, SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY
from smc_trader.data_provider import ShioajiDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester

start_date = "2025-01-01"
end_date = "2026-07-02"

cache_path = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-07-02.csv")
df_1m = pd.read_csv(cache_path)
df_1m['ts'] = pd.to_datetime(df_1m['ts'])
df_5m = resample_to_5m(df_1m)

class MarketBacktester(Backtester):
    def run(self, df_1m: pd.DataFrame):
        self.reset()
        df = df_1m.copy()
        df['equity'] = self.initial_capital
        n = len(df)
        bars = df.to_dict('records')
        
        for i in range(n):
            bar = bars[i]
            ts = bar['ts']
            close = bar['close']
            high = bar['high']
            low = bar['low']
            trend_5m = bar['trend_5m']
            
            # 1. 更新淨值
            current_equity = self.balance
            if self.position is not None:
                pos_dir = 1 if self.position['direction'] == 'LONG' else -1
                floating_profit = (close - self.position['entry_price']) * pos_dir * self.point_value
                current_equity += floating_profit
            
            self.equity_curve.append({
                'ts': ts,
                'equity': current_equity,
                'balance': self.balance
            })
            df.at[i, 'equity'] = current_equity

            # 1.5 檢查強平
            bar_time = ts.time()
            if self.isq_start <= bar_time <= self.isq_end:
                if self.position is not None:
                    self._force_close_position(bar, i, "ISQ")
                if self.pending_order is not None:
                    self.pending_order = None
                continue

            # 2. 處理持倉
            if self.position is not None:
                self._check_position_exit(bar, i)
                continue

            # 3. 處理掛單 (市價模式下通常不用，但保留以防萬一)
            if self.pending_order is not None:
                self.pending_order = None
                
            # 4. 尋找交易訊號
            # [A. 解放時間窗]：08:45 到 13:30 均可進場
            if not (datetime.time(8, 45) <= bar_time <= datetime.time(13, 30)):
                continue

            if 'is_volatile' in bar and not bar['is_volatile']:
                continue

            # [B. 取消限價回踩，改為市價追價成交]
            if trend_5m == "BULLISH":
                is_signal = bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low']
                if is_signal:
                    entry_type = "Sweep Low" if bar['sweep_low'] else ("MSS Bullish" if bar['mss_bullish'] else "CISD Bullish")
                    
                    # 市價進場 + 滑價
                    entry_price = close + self.slippage
                    
                    ob_low = bar['bullish_ob_low']
                    sl_price = ob_low if not np.isnan(ob_low) else bar['confirmed_sl_1m']
                    if np.isnan(sl_price):
                        sl_price = low - 15.0
                        
                    sl_points = entry_price - sl_price
                    if sl_points <= 5.0:
                        sl_price = entry_price - 20.0
                        sl_points = 20.0
                    if sl_points > self.max_sl_points:
                        sl_price = entry_price - self.max_sl_points
                        sl_points = self.max_sl_points
                        
                    tp_price = entry_price + sl_points * self.default_rr
                    
                    # 直接成為持倉
                    self.position = {
                        'direction': 'LONG',
                        'entry_type': entry_type,
                        'entry_price': entry_price,
                        'sl': sl_price,
                        'tp': tp_price,
                        'entry_time': ts,
                        'entry_idx': i
                    }

            elif trend_5m == "BEARISH":
                is_signal = bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high']
                if is_signal:
                    entry_type = "Sweep High" if bar['sweep_high'] else ("MSS Bearish" if bar['mss_bearish'] else "CISD Bearish")
                    
                    # 市價進場 + 滑價
                    entry_price = close - self.slippage
                    
                    ob_high = bar['bearish_ob_high']
                    sl_price = ob_high if not np.isnan(ob_high) else bar['confirmed_sh_1m']
                    if np.isnan(sl_price):
                        sl_price = high + 15.0
                        
                    sl_points = sl_price - entry_price
                    if sl_points <= 5.0:
                        sl_price = entry_price + 20.0
                        sl_points = 20.0
                    if sl_points > self.max_sl_points:
                        sl_price = entry_price + self.max_sl_points
                        sl_points = self.max_sl_points
                        
                    tp_price = entry_price - sl_points * self.default_rr
                    
                    # 直接成為持倉
                    self.position = {
                        'direction': 'SHORT',
                        'entry_type': entry_type,
                        'entry_price': entry_price,
                        'sl': sl_price,
                        'tp': tp_price,
                        'entry_time': ts,
                        'entry_idx': i
                    }

        return self.trades, df

def evaluate_market(mult, b_max):
    detector = SMCDetector(pullback_buffer_atr_mult=mult, pullback_buffer_max=b_max)
    df_5m_proc = detector.process_5m_structure(df_5m)
    df_1m_proc = detector.process_1m_signals(df_1m, df_5m_proc)
    
    backtester = MarketBacktester()
    trades, _ = backtester.run(df_1m_proc)
    
    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = (len(wins) / total_trades) * 100
        total_gain = sum([t['pnl'] for t in wins])
        total_loss = abs(sum([t['pnl'] for t in losses]))
        profit_factor = total_gain / total_loss if total_loss > 0 else 99.9
        net_profit = sum([t['pnl'] for t in trades])
    else:
        win_rate = profit_factor = net_profit = 0.0
        
    return {
        'trades': total_trades,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'net_profit': net_profit
    }

print("="*80)
print(" 解放雙限制 (08:45-13:30, 市價進場) 二維聯合網格掃描")
print("="*80)
mults = [0.6, 1.0, 1.4, 1.8, 2.2]
maxes = [30.0, 40.0, 50.0, 60.0]

print(f"{'mult \ max':<12} | " + " | ".join([f"{m:>10.1f}" for m in maxes]))
print("-" * 65)

for mult in mults:
    row_strs = []
    for b_max in maxes:
        res = evaluate_market(mult, b_max)
        row_strs.append(f"{res['trades']}T/{res['net_profit']/1000:+.1f}k")
    print(f"{mult:<12.1f} | " + " | ".join([f"{s:>10}" for s in row_strs]))
