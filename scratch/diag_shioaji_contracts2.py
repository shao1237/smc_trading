"""深入探測 Shioaji SDK (新介面) 的合約取用法。"""
import os, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import shioaji as sj
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

api = sj.Shioaji(simulation=True)
api.login(api_key=os.getenv("API_KEY"), secret_key=os.getenv("SECRET_KEY"))

fut = api.Contracts.Futures
print("Futures 類型:", type(fut))
print("Futures dir:", [a for a in dir(fut) if not a.startswith('_')])
print()

# 嘗試 .get() 各種參數
print("== Futures.get() 簽名 ==")
import inspect
try:
    print("get sig:", inspect.signature(fut.get))
except Exception as e:
    print("sig 失敗:", e)
print()

for arg in [None, "TXF", "TXFR1"]:
    try:
        r = fut.get(arg) if arg is not None else fut.get()
        print(f"Futures.get({arg!r}) → {type(r)}: {r}")
    except Exception as e:
        print(f"Futures.get({arg!r}) → 錯誤 {type(e).__name__}: {e}")
print()

# TXF group
try:
    txf = fut.TXF
    print("TXF 類型:", type(txf))
    print("TXF dir:", [a for a in dir(txf) if not a.startswith('_')])
    for arg in [None, "TXFR1", "TXFR1"]:
        try:
            r = txf.get(arg) if arg is not None else txf.get()
            print(f"  TXF.get({arg!r}) → {type(r)}: {r}")
        except Exception as e:
            print(f"  TXF.get({arg!r}) → 錯誤 {type(e).__name__}: {e}")
except Exception as e:
    print("TXF 存取失敗:", type(e).__name__, e)
print()

# 看看 Contracts 整體
print("== api.Contracts 頂層 ==")
print("Contracts dir:", [a for a in dir(api.Contracts) if not a.startswith('_')])
print()

# 嘗試 index 式
try:
    txf2 = fut["TXF"]
    print("fut['TXF'] →", type(txf2), txf2)
except Exception as e:
    print("fut['TXF'] 錯誤:", type(e).__name__, e)
print("== 完成 ==")