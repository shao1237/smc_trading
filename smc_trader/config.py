import os
from pathlib import Path
from dotenv import load_dotenv

# 讀取 .env 檔案
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Shioaji API 設定 ---
SHIOAJI_API_KEY = os.getenv("SHIOAJI_API_KEY") or os.getenv("API_KEY", "")
SHIOAJI_SECRET_KEY = os.getenv("SHIOAJI_SECRET_KEY") or os.getenv("SECRET_KEY", "")
SHIOAJI_SIMULATION = os.getenv("SHIOAJI_SIMULATION", "true").lower() == "true"


# --- 交易商品設定 ---
# 台指期小台（Mini-TAIEX，期交所代號 MTX / Shioaji 代號 MXF，每點 50 NTD）近月合約代碼為 "MXF" 加上年月（如 "MXF202607"）
# 或者是 "MXFR1" 代表小台近一月連續月；若要切換為微台（Micro-TAIEX，每點 10 NTD），合約代號為 "TMF" / "TMFR1"
TARGET_SYMBOL = "MXF"
CONTRACT_CODE = "MXFR1" # 預設使用小台 (MXF) 近一月連續月

# --- SMC 策略參數設定 ---
# 5M 大結構參數
SWING_WINDOW_5M = 5       # 5M Swing High/Low 的左右側比較窗口 (左右各 N 根)
# 1M 內部結構參數
SWING_WINDOW_1M = 3       # 1M Swing High/Low 的左右側比較窗口
VOLUME_MA_PERIOD = 20     # 成交量均線週期
VOLUME_MULT = 1.3         # 爆量判定倍數 (目前 K 棒成交量 / 均線成交量 >= VOLUME_MULT)

# --- 回測參數設定 ---
INITIAL_CAPITAL = 1000000.0  # 初始資金：1,000,000 NTD
FUTURES_POINT_VALUE = 50.0   # 台指期小台 (Shioaji: MXF / 期交所: MTX) 每點價值：50 NTD（預設）
BIG_TX_POINT_VALUE = 200.0     # 大台 TX 每點價值
MICRO_TX_POINT_VALUE = 10.0    # 微台 TMF 每點價值
MAX_GAP_FILTER_POINTS = 300.0  # 極端跳空過濾點數門檻
SLIPPAGE_POINTS = 2.0        # 每筆交易單邊滑價點數 (來回共 4 點)
COMMISSION_FEE = 20.0        # 每筆交易單邊手續費 NTD (小台來回預估共 40 元)
FUTURES_TAX_RATE = 0.00002   # 期貨交易稅稅率 (單邊十萬分之二，買賣各課徵一次)
TP1_RR = 2.0                 # 第一階段停利風險報酬比
DEFAULT_RR = 3.0             # 預設風險報酬比 (Risk-Reward Ratio，方案 B / CAND_9)
MAX_PENDING_BARS = 20        # 限價單觸發後，最多等待幾根 K 棒未成交則取消
MIN_SL_POINTS = 20.0         # 單筆交易最小止損點數下限
MAX_SL_POINTS = 110.0        # 單筆交易最大止損點數上限
MAX_POSITION_LOTS = 3       # 初始 2 口最多加碼 1 口，避免同方向訊號無上限擴倉
MIN_SIGNAL_LEVEL = 2         # 最低進場訊號星級 (1=Sweep, 2=MSS, 3=CISD)
DEFAULT_TIME_FILTER = True   # 預設啟用進場時間窗濾網
DEFAULT_ENTRY_MODE = "limit" # 預設進場方式
DEFAULT_SL_MODE = "two_stage"# 預設停損模式
DEFAULT_TP_MODE = "single"   # 預設停利模式
DEFAULT_ISQ_MODE = False     # 預設是否啟用當沖強制平倉
DEFAULT_ADD_ON_MODE = False  # 預設是否啟用加碼
ENTRY_WINDOW_START = "09:00"
ENTRY_WINDOW_END = "11:00"

# --- ATR 波動濾網參數 ---
ATR_PERIOD = 14              # ATR 計算週期
ATR_MA_PERIOD = 20           # ATR 移動平均週期 (衡量波動均值)
ATR_MULT = 0.9               # ATR 波動倍數門檻 (ATR14 >= MA * ATR_MULT)

# --- 當沖平倉參數 ---
INTRADAY_EXIT_START = "13:30"  # 強制平倉開始時間
INTRADAY_EXIT_END = "13:45"    # 強制平倉截止時間 (日盤結束)

# --- Telegram 設定 ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "-1004375180786")
TELEGRAM_SIGNAL_CHAT_ID = os.getenv("TELEGRAM_SIGNAL_CHAT_ID", "-1004375180786")       # 即時進場訊號頻道
TELEGRAM_SETTLEMENT_CHAT_ID = os.getenv("TELEGRAM_SETTLEMENT_CHAT_ID", "-1004387856503") # 平倉戰報績效頻道

# --- 資料庫/快取設定 ---
DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache")
os.makedirs(DATA_CACHE_DIR, exist_ok=True)
