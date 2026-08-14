import math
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
                 # --- 策略組合參數 --- 
                 time_filter: bool = False,
                 entry_mode: str = 'limit',
                 sl_mode: str = 'single',
                 tp_mode: str = 'two_stage',
                 isq_mode: bool = False,
                 add_on_mode: bool = True,
                 # --- 方案 A/B 比較用參數 ---
                 max_sl2_points: float = None,  # [方案A] SL2 獨立封頂距離。
                 addon_independent_legs: bool = False):  # [方案B] True＝加碼開一條獨立倉位
                 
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
        self.max_sl2_points = max_sl2_points if max_sl2_points is not None else max_sl_points
        self.addon_independent_legs = addon_independent_legs
        
        start_h, start_m = map(int, INTRADAY_EXIT_START.split(':'))
        end_h, end_m = map(int, INTRADAY_EXIT_END.split(':'))
        self.isq_start_min = start_h * 60 + start_m
        self.isq_end_min = end_h * 60 + end_m
        self.isq_start_sec = (start_h * 60 + start_m) * 60
        self.isq_end_sec = (end_h * 60 + end_m) * 60
        self.entry_start_sec = 9 * 3600
        self.entry_end_sec = 11 * 3600
        
        self.reset()

    def reset(self):
        self.balance = self.initial_capital
        self.trades: List[Dict[str, Any]] = []
        self.pending_orders: List[Dict[str, Any]] = []
        self.positions: List[Dict[str, Any]] = []

    def _close_qty(self, pos: Dict[str, Any], price: float, qty: float, reason: str, ts: Any):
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
            'net_points': pts,
            'pnl': pnl,
            'balance_after': self.balance,
            'rr_achieved': abs(pts / (pos['entry_price'] - pos['sl1'])) if pos.get('sl1') and (pos['entry_price'] - pos['sl1']) != 0 else 0
        })
        pos['qty'] -= qty

    def _check_single_position_exit(self, pos: Dict[str, Any], low: float, high: float, ts: Any) -> bool:
        closed_all = False
        if pos['direction'] == 'LONG':
            if self.sl_mode == 'two_stage' and pos['stage_sl'] == 1 and low <= pos['sl1']:
                self._close_qty(pos, pos['sl1'], math.ceil(pos['qty'] / 2.0), 'SL1', ts)
                pos['stage_sl'] = 2
                
            sl_final = pos['sl2'] if self.sl_mode == 'two_stage' else pos['sl1']
            if low <= sl_final:
                self._close_qty(pos, sl_final, pos['qty'], 'SL_Full', ts)
                closed_all = True
                
            if not closed_all:
                if self.tp_mode == 'two_stage' and pos['stage_tp'] == 1 and high >= pos['tp1']:
                    self._close_qty(pos, pos['tp1'], math.ceil(pos['qty'] / 2.0), 'TP1', ts)
                    pos['stage_tp'] = 2
                    pos['sl1'] = pos['entry_price']
                    pos['sl2'] = pos['entry_price']
                    
                if self.tp_mode == 'single' and high >= pos['tp2']:
                    self._close_qty(pos, pos['tp2'], pos['qty'], 'TP_Full', ts)
                    closed_all = True
        else: # SHORT
            if self.sl_mode == 'two_stage' and pos['stage_sl'] == 1 and high >= pos['sl1']:
                self._close_qty(pos, pos['sl1'], math.ceil(pos['qty'] / 2.0), 'SL1', ts)
                pos['stage_sl'] = 2
                
            sl_final = pos['sl2'] if self.sl_mode == 'two_stage' else pos['sl1']
            if high >= sl_final:
                self._close_qty(pos, sl_final, pos['qty'], 'SL_Full', ts)
                closed_all = True
                
            if not closed_all:
                if self.tp_mode == 'two_stage' and pos['stage_tp'] == 1 and low <= pos['tp1']:
                    self._close_qty(pos, pos['tp1'], math.ceil(pos['qty'] / 2.0), 'TP1', ts)
                    pos['stage_tp'] = 2
                    pos['sl1'] = pos['entry_price']
                    pos['sl2'] = pos['entry_price']
                    
                if self.tp_mode == 'single' and low <= pos['tp2']:
                    self._close_qty(pos, pos['tp2'], pos['qty'], 'TP_Full', ts)
                    closed_all = True
        return closed_all

    def _process_runner_and_reverse(self, close: float, ts: Any, is_1m_bearish: bool, is_1m_bullish: bool, is_bearish_entry: bool, is_bullish_entry: bool):
        surviving_positions = []
        for pos in self.positions:
            closed = False
            if self.tp_mode == 'two_stage' and pos['stage_tp'] == 2:
                if pos['direction'] == 'LONG' and is_1m_bearish:
                    self._close_qty(pos, close, pos['qty'], 'Runner_Rev', ts)
                    closed = True
                elif pos['direction'] == 'SHORT' and is_1m_bullish:
                    self._close_qty(pos, close, pos['qty'], 'Runner_Rev', ts)
                    closed = True
                    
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

    def _fill_pending_orders(self, low: float, high: float, opn: float, ts: Any):
        surviving_orders = []
        for o in self.pending_orders:
            filled = False
            fill_price = 0.0
            
            if o['direction'] == 'LONG' and low <= o['limit_p']:
                fill_price = min(o['limit_p'], opn)
                filled = True
            elif o['direction'] == 'SHORT' and high >= o['limit_p']:
                fill_price = max(o['limit_p'], opn)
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
                closed_all = self._check_single_position_exit(pos, low, high, ts)
                if not closed_all and pos['qty'] > 0:
                    self.positions.append(pos)
            else:
                if o['bars_pending'] < self.max_pending_bars:
                    surviving_orders.append(o)
                    
        self.pending_orders = surviving_orders

    def run(self, df_1m: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        self.reset()
        
        n = len(df_1m)
        if n == 0:
            return [], df_1m
            
        close_arr = df_1m['close'].values
        open_arr = df_1m['open'].values
        high_arr = df_1m['high'].values
        low_arr = df_1m['low'].values
        
        ts_series = pd.to_datetime(df_1m['ts'])
        ts_arr = ts_series.values
        sec_arr = (ts_series.dt.hour * 3600 + ts_series.dt.minute * 60 + ts_series.dt.second).values
        
        mss_bullish = df_1m['mss_bullish'].fillna(False).values
        mss_bearish = df_1m['mss_bearish'].fillna(False).values
        cisd_bullish = df_1m['cisd_bullish'].fillna(False).values
        cisd_bearish = df_1m['cisd_bearish'].fillna(False).values
        sweep_low = df_1m['sweep_low'].fillna(False).values
        sweep_high = df_1m['sweep_high'].fillna(False).values
        trend_5m = df_1m['trend_5m'].values
        
        is_volatile_arr = df_1m['is_volatile'].fillna(True).values if 'is_volatile' in df_1m.columns else np.ones(n, dtype=bool)
        
        is_1m_bearish_arr = mss_bearish | cisd_bearish | sweep_high
        is_1m_bullish_arr = mss_bullish | cisd_bullish | sweep_low
        is_bearish_entry_arr = (trend_5m == "BEARISH") & (mss_bearish | cisd_bearish | sweep_high)
        is_bullish_entry_arr = (trend_5m == "BULLISH") & (mss_bullish | cisd_bullish | sweep_low)
        
        b_ob_low = df_1m.get('bullish_ob_low', pd.Series([np.nan]*n)).values
        b_ob_high = df_1m.get('bullish_ob_high', pd.Series([np.nan]*n)).values
        leg_low_1m = df_1m.get('leg_low_1m', pd.Series([np.nan]*n)).values
        conf_sl_1m = df_1m.get('confirmed_sl_1m', pd.Series([np.nan]*n)).values
        
        br_ob_high = df_1m.get('bearish_ob_high', pd.Series([np.nan]*n)).values
        br_ob_low = df_1m.get('bearish_ob_low', pd.Series([np.nan]*n)).values
        leg_high_1m = df_1m.get('leg_high_1m', pd.Series([np.nan]*n)).values
        conf_sh_1m = df_1m.get('confirmed_sh_1m', pd.Series([np.nan]*n)).values

        for i in range(n - 1):
            ts = ts_arr[i]
            bar_sec = sec_arr[i]
            close = close_arr[i]
            high = high_arr[i]
            low = low_arr[i]
            opn = open_arr[i]
            
             # 1. 更新資產曲線移至主程式
            # 2. 更新掛單壽命
            for o in self.pending_orders:
                o['bars_pending'] += 1

            # 3. 當沖強平機制 (ISQ)
            if self.isq_mode and self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                self.pending_orders.clear()
                for pos in list(self.positions):
                    self._close_qty(pos, close, pos['qty'], "ISQ", ts)
                self.positions.clear()
                continue
                
            # 4. 檢查既有部位停損停利
            surviving_positions = []
            for pos in self.positions:
                closed_all = self._check_single_position_exit(pos, low, high, ts)
                if not closed_all and pos['qty'] > 0:
                    surviving_positions.append(pos)
            self.positions = surviving_positions
            
            # 5. 檢查 Runner 逃脫與反轉
            self._process_runner_and_reverse(
                close, ts, is_1m_bearish_arr[i], is_1m_bullish_arr[i], 
                is_bearish_entry_arr[i], is_bullish_entry_arr[i]
            )
            
            # 6. 掛單撮合 (內建同根 K 線停損檢查)
            self._fill_pending_orders(low, high, opn, ts)
            
            # 7. 尋找新訊號與掛單
            if self.time_filter and not (self.entry_start_sec <= bar_sec <= self.entry_end_sec):
                continue
            if not is_volatile_arr[i]:
                continue
                
            trigger_dir = None
            trigger_lvl = 0
            if is_bullish_entry_arr[i]:
                trigger_dir = 'LONG'
                trigger_lvl = 2 if (mss_bullish[i] or cisd_bullish[i]) else 1
            elif is_bearish_entry_arr[i]:
                trigger_dir = 'SHORT'
                trigger_lvl = 2 if (mss_bearish[i] or cisd_bearish[i]) else 1
                
            if not trigger_dir:
                continue
                
            # 加碼資格判定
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
            next_open = open_arr[i+1]
            
            if trigger_dir == 'LONG':
                v_ob_low = b_ob_low[i]
                v_conf_sl = conf_sl_1m[i]
                v_leg_low = leg_low_1m[i]
                v_ob_high = b_ob_high[i]
                
                sl1_base = v_ob_low if not np.isnan(v_ob_low) else (v_conf_sl if not np.isnan(v_conf_sl) else close - 15.0)
                sl2_base = v_leg_low if not np.isnan(v_leg_low) else sl1_base
                limit_p = v_ob_high if not np.isnan(v_ob_high) else close
                entry_p = next_open if self.entry_mode == 'market' else limit_p
                
                dist1 = max(20.0, min(self.max_sl_points, entry_p - sl1_base))
                dist2 = max(20.0, min(self.max_sl2_points, entry_p - sl2_base))
                sl1 = entry_p - dist1
                sl2 = min(sl1, entry_p - dist2)
                if self.sl_mode == 'single': sl2 = sl1
                
                tp1 = entry_p + dist1 * 2.0
                tp2 = entry_p + dist1 * self.default_rr
                
            else: # SHORT
                v_ob_high = br_ob_high[i]
                v_conf_sh = conf_sh_1m[i]
                v_leg_high = leg_high_1m[i]
                v_ob_low = br_ob_low[i]
                
                sl1_base = v_ob_high if not np.isnan(v_ob_high) else (v_conf_sh if not np.isnan(v_conf_sh) else close + 15.0)
                sl2_base = v_leg_high if not np.isnan(v_leg_high) else sl1_base
                limit_p = v_ob_low if not np.isnan(v_ob_low) else close
                entry_p = next_open if self.entry_mode == 'market' else limit_p
                
                dist1 = max(20.0, min(self.max_sl_points, sl1_base - entry_p))
                dist2 = max(20.0, min(self.max_sl2_points, sl2_base - entry_p))
                sl1 = entry_p + dist1
                sl2 = max(sl1, entry_p + dist2)
                if self.sl_mode == 'single': sl2 = sl1
                
                tp1 = entry_p - dist1 * 2.0
                tp2 = entry_p - dist1 * self.default_rr

            if is_addon:
                qty = 1.0
                if not self.addon_independent_legs:
                    # [現行行為 / 方案A沿用] 加碼覆蓋整個部位的 SL1/SL2/TP1/TP2
                    existing = self.positions[0] if len(self.positions) > 0 else self.pending_orders[0]
                    existing['sl1'] = sl1
                    existing['sl2'] = sl2
                    existing['tp1'] = tp1
                    existing['tp2'] = tp2
                    existing['signal_level'] = 2
                # [方案B] addon_independent_legs=True 時不覆蓋 existing，
                # 讓下面的建倉流程對這次加碼產生一筆獨立的 position/pending_order
                # （qty=1，自己的 entry/SL/TP），原始口數完全不受影響。
                
            if self.entry_mode == 'market':
                self.positions.append({
                    'direction': trigger_dir, 'qty': qty, 'entry_price': next_open,
                    'sl1': sl1, 'sl2': sl2, 'tp1': tp1, 'tp2': tp2,
                    'stage_sl': 1, 'stage_tp': 1, 'signal_level': trigger_lvl, 'entry_time': ts
                })
            else:
                self.pending_orders.append({
                    'direction': trigger_dir, 'qty': qty, 'limit_p': entry_p,
                    'sl1': sl1, 'sl2': sl2, 'tp1': tp1, 'tp2': tp2,
                    'bars_pending': 0, 'signal_level': trigger_lvl
                })

        return self.trades, df_1m
