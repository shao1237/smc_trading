import pandas as pd
import numpy as np
import datetime
from typing import List, Dict, Any, Optional, Tuple
from smc_trader.config import (
    INITIAL_CAPITAL, FUTURES_POINT_VALUE, SLIPPAGE_POINTS,
    COMMISSION_FEE, DEFAULT_RR, MAX_PENDING_BARS,
    INTRADAY_EXIT_START, INTRADAY_EXIT_END, MAX_SL_POINTS
)

class Backtester:
    """
    SMC+SNR 策略回測引擎 (高階模組化版本)。
    支援「市價/限價」、「單一/二階停損停利」、「嚴格加碼控制」等 64 種以上組合切換。
    精準重現實盤逐 Tick 撮合時序，解決「限價單同根 K 線逃逸停損」的未來函數。
    """
    def __init__(self, initial_capital: float = INITIAL_CAPITAL,
                 point_value: float = FUTURES_POINT_VALUE,
                 slippage: float = SLIPPAGE_POINTS,
                 commission: float = COMMISSION_FEE,
                 default_rr: float = DEFAULT_RR,
                 max_pending_bars: int = MAX_PENDING_BARS,
                 max_sl_points: float = MAX_SL_POINTS,
                 # --- 策略組合參數 (預設為 74萬/49%勝率 黃金組合) ---
                 time_filter: bool = False,       # True=只限 09-11, False=全時段
                 entry_mode: str = 'limit',       # 'limit' 限價回踩, 'market' 市價追價
                 sl_mode: str = 'single',         # 'single' 單一停損, 'two_stage' 二階停損
                 tp_mode: str = 'two_stage',      # 'single' 單一 4.8R, 'two_stage' 二階保本+純1M反轉
                 isq_mode: bool = False,          # True=13:30強平, False=允許留倉
                 add_on_mode: bool = True):       # True=允許 1星轉2星加碼, False=完全禁止
                 
        self.initial_capital = initial_capital
        self.point_value = point_value
        self.slippage = slippage
        self.commission = commission
        self.default_rr = default_rr
        self.max_pending_bars = max_pending_bars
        self.max_sl_points = max_sl_points
        
        self.time_filter = time_filter
        self.entry_mode = entry_mode
        self.sl_mode = sl_mode
        self.tp_mode = tp_mode
        self.isq_mode = isq_mode
        self.add_on_mode = add_on_mode
        
        # 解析當沖平倉時間
        start_h, start_m = map(int, INTRADAY_EXIT_START.split(':'))
        end_h, end_m = map(int, INTRADAY_EXIT_END.split(':'))
        self.isq_start = datetime.time(start_h, start_m)
        self.isq_end = datetime.time(end_h, end_m)
        
        self.reset()

    def reset(self):
        """重置回測狀態"""
        self.balance = self.initial_capital
        self.equity_curve: List[Dict[str, Any]] = []
        self.trades: List[Dict[str, Any]] = []
        
        self.pending_orders: List[Dict[str, Any]] = []
        self.positions: List[Dict[str, Any]] = []

    def _close_qty(self, pos: Dict[str, Any], price: float, qty: float, reason: str, ts: datetime.datetime):
        if qty <= 0: return
        dir_m = 1 if pos['direction'] == 'LONG' else -1
        pts = (price - pos['entry_price']) * dir_m - 2.0 * self.slippage
        pnl = pts * self.point_value * qty - 2.0 * self.commission * qty
        self.balance += pnl
        
        self.trades.append({
            'direction': pos['direction'],
            'entry_time': pos.get('entry_time', ts),
            'entry_price': pos['entry_price'],
            'exit_time': ts,
            'exit_price': price,
            'exit_type': reason,
            'qty': qty,
            'pnl': pnl,
            'balance_after': self.balance,
            'rr_achieved': abs(pts / (pos['entry_price'] - pos['sl1'])) if pos.get('sl1') and (pos['entry_price'] - pos['sl1']) != 0 else 0
        })
        pos['qty'] -= qty

    def _check_single_position_exit(self, pos: Dict[str, Any], bar: Dict[str, Any]) -> bool:
        low, high, ts = bar['low'], bar['high'], bar['ts']
        closed_all = False
        
        if pos['direction'] == 'LONG':
            if self.sl_mode == 'two_stage' and pos['stage_sl'] == 1 and low <= pos['sl1']:
                self._close_qty(pos, pos['sl1'], pos['qty'] / 2.0, 'SL1', ts)
                pos['stage_sl'] = 2
                
            sl_final = pos['sl2'] if self.sl_mode == 'two_stage' else pos['sl1']
            if low <= sl_final:
                self._close_qty(pos, sl_final, pos['qty'], 'SL_Full', ts)
                closed_all = True
                
            if not closed_all:
                if self.tp_mode == 'two_stage' and pos['stage_tp'] == 1 and high >= pos['tp1']:
                    self._close_qty(pos, pos['tp1'], pos['qty'] / 2.0, 'TP1', ts)
                    pos['stage_tp'] = 2
                    pos['sl1'] = pos['entry_price']
                    pos['sl2'] = pos['entry_price']
                    
                if self.tp_mode == 'single' and high >= pos['tp2']:
                    self._close_qty(pos, pos['tp2'], pos['qty'], 'TP_Full', ts)
                    closed_all = True
        else: # SHORT
            if self.sl_mode == 'two_stage' and pos['stage_sl'] == 1 and high >= pos['sl1']:
                self._close_qty(pos, pos['sl1'], pos['qty'] / 2.0, 'SL1', ts)
                pos['stage_sl'] = 2
                
            sl_final = pos['sl2'] if self.sl_mode == 'two_stage' else pos['sl1']
            if high >= sl_final:
                self._close_qty(pos, sl_final, pos['qty'], 'SL_Full', ts)
                closed_all = True
                
            if not closed_all:
                if self.tp_mode == 'two_stage' and pos['stage_tp'] == 1 and low <= pos['tp1']:
                    self._close_qty(pos, pos['tp1'], pos['qty'] / 2.0, 'TP1', ts)
                    pos['stage_tp'] = 2
                    pos['sl1'] = pos['entry_price']
                    pos['sl2'] = pos['entry_price']
                    
                if self.tp_mode == 'single' and low <= pos['tp2']:
                    self._close_qty(pos, pos['tp2'], pos['qty'], 'TP_Full', ts)
                    closed_all = True
                    
        return closed_all

    def _process_runner_and_reverse(self, bar: Dict[str, Any]):
        is_1m_bearish = bar['mss_bearish'] or bar['sweep_high']
        is_1m_bullish = bar['mss_bullish'] or bar['sweep_low']
        
        is_bearish_entry = (bar['trend_5m'] == "BEARISH") and (bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high'])
        is_bullish_entry = (bar['trend_5m'] == "BULLISH") and (bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low'])
        
        ts = bar['ts']
        close = bar['close']
        
        surviving_positions = []
        for pos in self.positions:
            closed = False
            
            # Runner 敏銳逃脫 (純 1M 訊號)
            if self.tp_mode == 'two_stage' and pos['stage_tp'] == 2:
                if pos['direction'] == 'LONG' and is_1m_bearish:
                    self._close_qty(pos, close, pos['qty'], 'Runner_Rev', ts)
                    closed = True
                elif pos['direction'] == 'SHORT' and is_1m_bullish:
                    self._close_qty(pos, close, pos['qty'], 'Runner_Rev', ts)
                    closed = True
                    
            # 完整反向訊號強制平倉 (5M+1M)
            if not closed:
                if pos['direction'] == 'LONG' and is_bearish_entry:
                    self._close_qty(pos, close, pos['qty'], 'Reverse', ts)
                    closed = True
                elif pos['direction'] == 'SHORT' and is_bullish_entry:
                    self._close_qty(pos, close, pos['qty'], 'Reverse', ts)
                    closed = True
                    
            if not closed and pos['qty'] > 0:
                surviving_positions.append(pos)
                
        self.positions = surviving_positions
        
        if is_bearish_entry:
            self.pending_orders = [o for o in self.pending_orders if o['direction'] != 'LONG']
        if is_bullish_entry:
            self.pending_orders = [o for o in self.pending_orders if o['direction'] != 'SHORT']

    def _fill_pending_orders(self, bar: Dict[str, Any]):
        low, high, ts = bar['low'], bar['high'], bar['ts']
        
        surviving_orders = []
        for o in self.pending_orders:
            filled = False
            fill_price = 0.0
            
            # 悲觀撮合：考慮開盤跳空越過限價的狀況
            if o['direction'] == 'LONG' and low <= o['limit_p']:
                fill_price = min(o['limit_p'], bar['open'])
                filled = True
            elif o['direction'] == 'SHORT' and high >= o['limit_p']:
                fill_price = max(o['limit_p'], bar['open'])
                filled = True
                
            if filled:
                pos = {
                    'direction': o['direction'],
                    'qty': o['qty'],
                    'entry_price': fill_price,
                    'sl1': o['sl1'], 'sl2': o['sl2'],
                    'tp1': o['tp1'], 'tp2': o['tp2'],
                    'stage_sl': 1, 'stage_tp': 1,
                    'signal_level': o['signal_level'],
                    'entry_time': ts
                }
                # 【關鍵修復】: 同根 K 線內成交後，立刻檢查是否在同根 K 線內也被停損 (悲觀判定)
                closed_all = self._check_single_position_exit(pos, bar)
                if not closed_all and pos['qty'] > 0:
                    self.positions.append(pos)
            else:
                if o['bars_pending'] < self.max_pending_bars:
                    surviving_orders.append(o)
                    
        self.pending_orders = surviving_orders

    def run(self, df_1m: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        self.reset()
        
        df = df_1m.copy()
        df['equity'] = self.initial_capital
        n = len(df)
        bars = df.to_dict('records')
        
        for i in range(n - 1):
            bar = bars[i]
            next_bar = bars[i+1]
            ts = bar['ts']
            close = bar['close']
            bar_time = ts.time()
            
            # 1. 更新資產曲線
            current_equity = self.balance
            for pos in self.positions:
                pos_dir = 1 if pos['direction'] == 'LONG' else -1
                current_equity += (close - pos['entry_price']) * pos_dir * self.point_value
            self.equity_curve.append({'ts': ts, 'equity': current_equity, 'balance': self.balance})
            df.at[i, 'equity'] = current_equity

            # 2. 更新掛單壽命
            for o in self.pending_orders:
                o['bars_pending'] += 1

            # 3. 當沖強平機制 (ISQ)
            if self.isq_mode and self.isq_start <= bar_time <= self.isq_end:
                self.pending_orders.clear()
                for pos in list(self.positions):
                    self._close_qty(pos, close, pos['qty'], "ISQ", ts)
                self.positions.clear()
                continue
                
            # 4. 檢查既有部位停損停利
            surviving_positions = []
            for pos in self.positions:
                closed_all = self._check_single_position_exit(pos, bar)
                if not closed_all and pos['qty'] > 0:
                    surviving_positions.append(pos)
            self.positions = surviving_positions
            
            # 5. 檢查 Runner 逃脫與反轉
            self._process_runner_and_reverse(bar)
            
            # 6. 掛單撮合 (內建同根 K 線停損檢查)
            self._fill_pending_orders(bar)
            
            # 7. 尋找新訊號與掛單
            if self.time_filter and not (datetime.time(9, 0) <= bar_time <= datetime.time(11, 0)):
                continue
            if 'is_volatile' in bar and not bar['is_volatile']:
                continue
                
            is_bearish_entry = (bar['trend_5m'] == "BEARISH") and (bar['mss_bearish'] or bar['cisd_bearish'] or bar['sweep_high'])
            is_bullish_entry = (bar['trend_5m'] == "BULLISH") and (bar['mss_bullish'] or bar['cisd_bullish'] or bar['sweep_low'])
            
            trigger_dir = None
            trigger_lvl = 0
            if is_bullish_entry:
                trigger_dir = 'LONG'
                trigger_lvl = 2 if (bar['mss_bullish'] or bar['cisd_bullish']) else 1
            elif is_bearish_entry:
                trigger_dir = 'SHORT'
                trigger_lvl = 2 if (bar['mss_bearish'] or bar['cisd_bearish']) else 1
                
            if not trigger_dir:
                continue
                
            # 加碼資格判定 (嚴格 1星轉2星)
            can_enter = False
            is_addon = False
            if len(self.positions) == 0 and len(self.pending_orders) == 0:
                can_enter = True
            elif self.add_on_mode and (len(self.positions) + len(self.pending_orders)) == 1:
                existing = self.positions[0] if len(self.positions) > 0 else self.pending_orders[0]
                if existing['direction'] == trigger_dir and existing['signal_level'] == 1 and trigger_lvl == 2:
                    can_enter = True
                    is_addon = True
                    
            if not can_enter:
                continue
                
            # 參數計算
            qty = 2.0
            entry_p, sl1, sl2, tp1, tp2 = 0.0, 0.0, 0.0, 0.0, 0.0
            
            if trigger_dir == 'LONG':
                sl1_base = bar['bullish_ob_low'] if pd.notna(bar['bullish_ob_low']) else (bar['confirmed_sl_1m'] if pd.notna(bar['confirmed_sl_1m']) else close - 15.0)
                sl2_base = bar['leg_low_1m'] if pd.notna(bar['leg_low_1m']) else sl1_base
                limit_p = bar['bullish_ob_high'] if pd.notna(bar.get('bullish_ob_high', np.nan)) else close
                entry_p = next_bar['open'] if self.entry_mode == 'market' else limit_p
                
                dist1 = max(20.0, min(self.max_sl_points, entry_p - sl1_base))
                dist2 = max(20.0, min(self.max_sl_points, entry_p - sl2_base))
                sl1 = entry_p - dist1
                sl2 = min(sl1, entry_p - dist2)
                if self.sl_mode == 'single': sl2 = sl1
                
                tp1 = entry_p + dist1 * 2.0
                tp2 = entry_p + dist1 * self.default_rr
                
            else: # SHORT
                sl1_base = bar['bearish_ob_high'] if pd.notna(bar['bearish_ob_high']) else (bar['confirmed_sh_1m'] if pd.notna(bar['confirmed_sh_1m']) else close + 15.0)
                sl2_base = bar['leg_high_1m'] if pd.notna(bar['leg_high_1m']) else sl1_base
                limit_p = bar['bearish_ob_low'] if pd.notna(bar.get('bearish_ob_low', np.nan)) else close
                entry_p = next_bar['open'] if self.entry_mode == 'market' else limit_p
                
                dist1 = max(20.0, min(self.max_sl_points, sl1_base - entry_p))
                dist2 = max(20.0, min(self.max_sl_points, sl2_base - entry_p))
                sl1 = entry_p + dist1
                sl2 = max(sl1, entry_p + dist2)
                if self.sl_mode == 'single': sl2 = sl1
                
                tp1 = entry_p - dist1 * 2.0
                tp2 = entry_p - dist1 * self.default_rr

            # 建倉執行
            if is_addon:
                # 實盤中加碼 1 口並覆蓋新 SL/TP
                qty = 1.0
                existing = self.positions[0] if len(self.positions) > 0 else self.pending_orders[0]
                existing['sl1'] = sl1
                existing['sl2'] = sl2
                existing['tp1'] = tp1
                existing['tp2'] = tp2
                existing['signal_level'] = 2
                
            if self.entry_mode == 'market':
                self.positions.append({
                    'direction': trigger_dir, 'qty': qty, 'entry_price': next_bar['open'],
                    'sl1': sl1, 'sl2': sl2, 'tp1': tp1, 'tp2': tp2,
                    'stage_sl': 1, 'stage_tp': 1, 'signal_level': trigger_lvl, 'entry_time': ts
                })
            else:
                self.pending_orders.append({
                    'direction': trigger_dir, 'qty': qty, 'limit_p': entry_p,
                    'sl1': sl1, 'sl2': sl2, 'tp1': tp1, 'tp2': tp2,
                    'bars_pending': 0, 'signal_level': trigger_lvl
                })

        df.at[n-1, 'equity'] = self.balance
        return self.trades, df
