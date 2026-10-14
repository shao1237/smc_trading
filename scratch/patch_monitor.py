import sys
import re

with open('smc_trader/monitor.py', 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Update __init__
init_target = '    def __init__(self, mode: str = "mock", api_key: str = "", secret_key: str = ""):'
init_replacement = '''    def __init__(self, mode: str = "mock", api_key: str = "", secret_key: str = "",
                 time_filter: bool = False, entry_mode: str = 'limit', sl_mode: str = 'single',
                 tp_mode: str = 'two_stage', isq_mode: bool = False, add_on_mode: bool = True):
        self.time_filter = time_filter
        self.entry_mode = entry_mode
        self.sl_mode = sl_mode
        self.tp_mode = tp_mode
        self.isq_mode = isq_mode
        self.add_on_mode = add_on_mode
        
        self.mode = mode
        self.api_key = api_key
        self.secret_key = secret_key'''

code = code.replace(init_target + '\n        self.mode = mode\n        self.api_key = api_key\n        self.secret_key = secret_key', init_replacement)

# 2. Add-on mode check in _handle_signal_action
handle_target = '''        # 已經有部位的情況：處理反向平倉、或是同向加碼
        if pos is not None and not is_closing:'''
handle_replacement = '''        # 已經有部位的情況：處理反向平倉、或是同向加碼
        if pos is not None and not is_closing:
            if not self.add_on_mode and direction == pos['direction']:
                logger.info(f"[{direction}] 收到同向訊號 {signal_tg_name}，但策略設定為不加碼，忽略此訊號。")
                return'''
code = code.replace(handle_target, handle_replacement)

# 3. Modify _check_position_settlement to support tp_mode and sl_mode
# Actually, I'll just rewrite _check_position_settlement entirely using a regex replace.
settlement_pattern = re.compile(r'    def _check_position_settlement\(self, last_bar: Dict\[str, Any\]\):.*?(?=    def _check_active_position|    def _update_ui|    def __del__|$)', re.DOTALL)

new_settlement = '''    def _check_position_settlement(self, last_bar: Dict[str, Any]):
        """即時檢查持倉是否到達 TP1 (3.0x RR)、保本點 SL、或反轉訊號，並自動送出平倉委託"""
        pos = self.active_position
        if pos is None:
            return

        if 'pending_close' in pos:
            return

        price = last_bar['close']
        high = last_bar['high']
        low = last_bar['low']
        total_lots = pos.get('lots', 2)

        # Stage 1: 尚未到達 TP1
        if pos['stage'] == 1:
            if not pos.get('sl1_hit', False):
                is_sl_hit = (low <= pos['sl']) if pos['direction'] == 'LONG' else (high >= pos['sl'])
                if is_sl_hit:
                    if self.sl_mode == 'two_stage' and pos.get('sl2') and not np.isnan(pos['sl2']):
                        close_lots = math.ceil(total_lots / 2)
                        if close_lots >= total_lots:
                            self._send_close_order(total_lots, 'SL', "🛑 觸及 SL 停損價 (部位不足，全數停損)")
                        else:
                            pos['sl1_hit'] = True
                            self._send_close_order(close_lots, 'SL1', "🛑 觸及 SL1 停損價 (分批停損)")
                        return
                    else:
                        self._send_close_order(total_lots, 'SL', "🛑 觸及 SL 停損價")
                        return
            else:
                if self.sl_mode == 'two_stage' and pos.get('sl2') and not np.isnan(pos['sl2']):
                    is_sl2_hit = (low <= pos['sl2']) if pos['direction'] == 'LONG' else (high >= pos['sl2'])
                    if is_sl2_hit:
                        remain_lots = pos.get('remaining_lots', total_lots - math.ceil(total_lots / 2))
                        if remain_lots > 0:
                            self._send_close_order(remain_lots, 'FINAL', "🛑 觸及 SL2 停損價 (最終停損)")
                        return

            # Check TP
            if self.tp_mode == 'two_stage':
                is_tp1_hit = (high >= pos['tp1']) if pos['direction'] == 'LONG' else (low <= pos['tp1'])
                if is_tp1_hit:
                    if pos.get('sl1_hit', False):
                        remain_lots = pos.get('remaining_lots', total_lots - math.ceil(total_lots / 2))
                        if remain_lots > 0:
                            self._send_close_order(remain_lots, 'FINAL', "🎯 觸及 TP1 目標 (剩餘部位全平)")
                        return
                    else:
                        close_lots = math.ceil(total_lots / 2)
                        remain_lots = total_lots - close_lots
                        stage = 'FINAL' if remain_lots <= 0 else 'TP1'
                        reason = f"🎯 到達 TP1 第一目標 (分批停利)" if remain_lots > 0 else f"🎯 到達 TP1 (全平)"
                        self._send_close_order(close_lots, stage, reason)
                        return
            else:
                # Single TP (using tp2 if available, else tp1 for backwards compatibility)
                tp_target = pos.get('tp2', pos['tp1'])
                if pd.isna(tp_target): tp_target = pos['tp1']
                is_tp_hit = (high >= tp_target) if pos['direction'] == 'LONG' else (low <= tp_target)
                if is_tp_hit:
                    remain_lots = pos.get('remaining_lots', total_lots)
                    self._send_close_order(remain_lots, 'FINAL', "🎯 觸及單一停利目標 (全平)")
                    return

        # Stage 2: 已於 TP1 平掉一部分且保本
        elif pos['stage'] == 2 and self.tp_mode == 'two_stage':
            closed = False
            reason = ""
            is_volatile = last_bar.get('is_volatile', True)
            
            if pos['direction'] == 'LONG':
                if low <= pos['sl']:
                    reason, closed = "🛑 觸及進場保本價", True
                elif (last_bar['mss_bearish'] or last_bar['sweep_high']) and is_volatile:
                    reason, closed = "🚨 檢測到反向空頭 SMC 訊號", True
            else:
                if high >= pos['sl']:
                    reason, closed = "🛑 觸及進場保本價", True
                elif (last_bar['mss_bullish'] or last_bar['sweep_low']) and is_volatile:
                    reason, closed = "🚨 檢測到反向多頭 SMC 訊號", True
                    
            if closed:
                remain_lots = pos.get('remaining_lots', total_lots - math.ceil(total_lots / 2))
                self._send_close_order(remain_lots, 'FINAL', reason)

'''
code = settlement_pattern.sub(new_settlement, code)

with open('smc_trader/monitor.py', 'w', encoding='utf-8') as f:
    f.write(code)

print("monitor.py 已經成功修補支援全參數化！")
