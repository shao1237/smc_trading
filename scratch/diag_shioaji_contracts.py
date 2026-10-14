"""診斷 Shioaji 模擬環境器貨合約清單，找出 TXF group 是否可用及正確代碼。"""
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import shioaji as sj
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_KEY = os.getenv("API_KEY", "")
SECRET_KEY = os.getenv("SECRET_KEY", "")
SIMULATION = os.getenv("SHIOAJI_SIMULATION", "true").lower() == "true"

print(f"== 連線參數 ==")
print(f"simulation={SIMULATION}")
print(f"API_KEY 有值={bool(API_KEY)}  長度={len(API_KEY)}")
print(f"SECRET_KEY 有值={bool(SECRET_KEY)}  長度={len(SECRET_KEY)}")
print()

api = sj.Shioaji(simulation=SIMULATION)
print("登入中...")
accounts = api.login(api_key=API_KEY, secret_key=SECRET_KEY)
print(f"登入成功！accounts={accounts}")
print()

# 直接嘗試存取 Futures.TXF
print("== 嘗試 api.Contracts.Futures.TXF ==")
try:
    fut = api.Contracts.Futures
    print(f"Futures 類型: {type(fut)}")
    print(f"Futures 屬性(前50): {[a for a in dir(fut) if not a.startswith('_')][:50]}")
except Exception as e:
    print(f"存取 api.Contracts.Futures 失敗: {e}")
print()

# 嘗試 TXF
print("== 嘗試 Futures.TXF ==")
try:
    txf = api.Contracts.Futures.TXF
    print(f"TXF 取得成功，類型: {type(txf)}")
    # 列舉其中合約
    try:
        codes = [c for c in dir(txf) if not c.startswith('_')]
        print(f"TXF 下合約代碼: {codes}")
    except Exception as e2:
        print(f"列舉 TXF 下代碼失敗: {e2}")
except Exception as e:
    print(f"!! Futures.TXF 失敗: {type(e).__name__}: {e}")
print()

# 嘗試列出所有 Futures 的 group
print("== Futures 所有 group ==")
try:
    groups = [a for a in dir(api.Contracts.Futures) if not a.startswith('_')]
    print(f"group 列表: {groups}")
except Exception as e:
    print(f"列舉 group 失敗: {e}")
print()

# 嘗試用 TFE / 台指期指數期貨相關
print("== 嘗試其他可能 group ==")
for name in ["TFE", "TX", "MTX", "TXF"]:
    try:
        obj = getattr(api.Contracts.Futures, name, None)
        if obj is not None:
            try:
                codes = [c for c in dir(obj) if not c.startswith('_')]
                print(f"Futures.{name} 存在 → 代碼: {codes[:30]}")
            except Exception:
                print(f"Futures.{name} 存在 → 無法列舉代碼")
        else:
            print(f"Futures.{name} → 無此屬性")
    except Exception as e:
        print(f"Futures.{name} → {e}")

print()
print("== 完成 ==")