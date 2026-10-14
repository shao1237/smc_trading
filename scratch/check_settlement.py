import sys
import datetime
from smc_trader.monitor import LiveMonitor

monitor = LiveMonitor(mode="mock")
monitor.active_position = {
    'direction': 'LONG', 
    'entry_price': 29191.0, 
    'sl': 33671.0, 
    'sl1_hit': False, 
    'tp1': 33983.0, 
    'stage': 1, 
    'signal_level': 2, 
    'lots': 20, 
    'real_entry_price': 29191.0, 
    'sl2': 33605.0
}

cb = {
    'ts': datetime.datetime.now(),
    'open': 33000.0,
    'high': 33000.0,
    'low': 32900.0,
    'close': 32950.0,
    'volume': 100
}



print("Before check:", monitor.active_position)
try:
    monitor._check_position_settlement(cb)
except Exception as e:
    print("Exception caught:", e)

print("After check 1:", monitor.active_position)

cb2 = {
    'ts': datetime.datetime.now(),
    'open': 32900.0,
    'high': 32900.0,
    'low': 32800.0,
    'close': 32850.0,
    'volume': 100
}
try:
    monitor._check_position_settlement(cb2)
except Exception as e:
    print("Exception 2 caught:", e)
    
print("After check 2:", monitor.active_position)
