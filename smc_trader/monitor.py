import os
import sys
import time
import math
import datetime
import numpy as np
import pandas as pd
import shioaji as sj
import shioaji.constant as sc
from typing import List, Dict, Any, Optional
from smc_trader.config import (
    SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, SHIOAJI_SIMULATION,
    SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT,
    DEFAULT_RR, MAX_SL_POINTS, TELEGRAM_SIGNAL_CHAT_ID, TELEGRAM_SETTLEMENT_CHAT_ID,
    SLIPPAGE_POINTS, COMMISSION_FEE, ATR_MULT, MAX_POSITION_LOTS,
    ENTRY_WINDOW_START, ENTRY_WINDOW_END, INTRADAY_EXIT_START, INTRADAY_EXIT_END
)
from smc_trader.smc_detector import SMCDetector
from smc_trader.telegram_sender import send_telegram_notification
from smc_trader.logger import get_logger

# ANSI 顏色設定
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_BLUE = "\033[94m"
C_CYAN = "\033[96m"
C_BOLD = "\033[1m"
C_RESET = "\033[0m"

# [FIX] 模擬持倉損益計算常數。
# config.py 的 FUTURES_POINT_VALUE(200.0)是給「大台」用的，
# 但本檔案下單/log 訊息用的是「小台 (MTX)」(見 _place_simulated_2stage_order 的 log 文字)，
# 小台每口每點 50 NTD，故獨立定義，不直接沿用 FUTURES_POINT_VALUE。
MINI_POINT_VALUE = 50.0

# config.py 的 SLIPPAGE_POINTS / COMMISSION_FEE 註解皆為「單邊」，來回各要乘以 2。
# 原本 monitor.py 的舊公式用的是「-2.0 點」與「-100 元」，
# 那其實只等於單邊滑價(2點)、和單口單邊成本的 2 倍(=來回100元/口)，
# 且完全沒有依口數縮放 —— 也就是說，就算原本標榜的是「2 口」，
# PnL 數字實際上一直只是照 1 口去算的。這裡統一改成正確依口數縮放。
ROUNDTRIP_SLIPPAGE_PTS = SLIPPAGE_POINTS * 2       # 來回滑價點數
ROUNDTRIP_COMMISSION_PER_LOT = COMMISSION_FEE * 2  # 每口來回手續費 (NTD)

logger = get_logger()

class LiveMonitor:
    """
    SMC+SNR 台指期即時監控器。
    動態接收 (或模擬) 報價，合建成 1M 與 5M K 線，並即時識別 SMC 指標與信號。
    """
    def __init__(self, mode: str = "mock", api_key: str = "", secret_key: str = "",
                 time_filter: bool = True, entry_mode: str = 'limit', sl_mode: str = 'single',
                 tp_mode: str = 'two_stage', isq_mode: bool = True, add_on_mode: bool = True):
        self.time_filter = time_filter
        start_h, start_m = map(int, ENTRY_WINDOW_START.split(":"))
        end_h, end_m = map(int, ENTRY_WINDOW_END.split(":"))
        self.entry_start_sec = (start_h * 60 + start_m) * 60
        self.entry_end_sec = (end_h * 60 + end_m) * 60
        exit_start_h, exit_start_m = map(int, INTRADAY_EXIT_START.split(":"))
        exit_end_h, exit_end_m = map(int, INTRADAY_EXIT_END.split(":"))
        self.isq_start_sec = (exit_start_h * 60 + exit_start_m) * 60
        self.isq_end_sec = (exit_end_h * 60 + exit_end_m) * 60
        self.entry_mode = entry_mode
        self.sl_mode = sl_mode
        self.tp_mode = tp_mode
        self.isq_mode = isq_mode
        self.add_on_mode = add_on_mode
        
        self.mode = mode
        self.api_key = api_key
        self.secret_key = secret_key
        self.detector = SMCDetector(
            swing_window_5m=SWING_WINDOW_5M,
            swing_window_1m=SWING_WINDOW_1M,
            volume_ma_period=VOLUME_MA_PERIOD,
            volume_mult=VOLUME_MULT,
            atr_mult=ATR_MULT,
            pullback_buffer_pts=20.0
        )
        
        # 歷史 1M K 線數據庫
        self.history_1m: List[Dict[str, Any]] = []

        # 當前進行中的 1M K 線
        # [FIX] 此屬性曾在 commit 86fb853 被誤刪，導致 on_tick 首次觸發時
        # 直接丟出 AttributeError（且該例外會被 Shioaji 背景執行緒吃掉，
        # 表面上完全看不出來，只會呈現「訂閱成功後就不再有任何 tick 更新」）。
        self.current_bar_1m: Optional[Dict[str, Any]] = None

        # 當前模擬/實盤持倉追蹤 (二階段停利與保本管理)
        self.active_position: Optional[Dict[str, Any]] = None
        self.mock_pending_order: Optional[Dict[str, Any]] = None

        # 最近一次收到 tick 的時間，供健康檢查（多久沒收到報價）使用
        self.last_tick_time: Optional[datetime.datetime] = None

        # Shioaji API / 合約物件；於 _run_shioaji() 中實際賦值，
        # 供 _place_simulated_2stage_order() 送出模擬單使用
        self.api: Optional[Any] = None
        self.contract: Optional[Any] = None

        # 預先載入一部分歷史數據以讓 Swing Points 能夠在初始時就能被計算
        self._init_balance_file()
        # [FIX] shioaji 模式延後到 _run_shioaji() 裡、self.api 登入完成後才呼叫
        # _init_history()，這樣才能在載入舊快取後，用已登入的 API 補拉缺口到現在，
        # 而不是每次啟動都直接沿用一份可能已經放了好幾天的舊快取（trend_5m 判斷
        # 因此可能繼承到早就過期、跟當下市況無關的結構狀態）。mock 模式不需要
        # 真實補拉，維持原本立即載入的行為。
        if self.mode != "shioaji":
            self._init_history()

    def _init_history(self):
        """生成或加載初始歷史數據，避免一開始無 Swing 點"""
        logger.info("正在載入初始歷史數據，建立結構基礎...")
        
        # 1. 嘗試從快取數據加載真實數據 (僅在 shioaji 模式或快取存在時)
        from smc_trader.config import DATA_CACHE_DIR
        import glob
        
        # [FIX] 優先使用固定檔名的「滾動快取」(shioaji_TXFR1_latest.csv)。
        # 原本用 os.path.getmtime 在一堆 shioaji_TXFR1_{start}_{end}.csv 裡挑
        # 「最後修改時間最新」的檔案，這個判斷方式不可靠——只要哪天手動重新
        # 產生了一份舊日期區間的檔案，mtime 會變最新，反而蓋過真正日期較新、
        # 但很久沒被動過的檔案。滾動檔名固定、持續被 _backfill_history_gap()
        # / _save_rolling_cache() 更新，不會有這個問題。
        rolling_cache = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_latest.csv")
        if os.path.exists(rolling_cache):
            latest_cache = rolling_cache
        else:
            cache_files = glob.glob(os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_*.csv"))
            latest_cache = max(cache_files, key=os.path.getmtime) if cache_files else None

        if latest_cache:
            try:
                df_cache = pd.read_csv(latest_cache)
                df_cache['ts'] = pd.to_datetime(df_cache['ts'])
                # 只取得最後 1000 根 1M K 線作為初始歷史數據
                df_init = df_cache.tail(1000).copy()
                for _, r in df_init.iterrows():
                    self.history_1m.append({
                        'ts': r['ts'],
                        'open': float(r['open']),
                        'high': float(r['high']),
                        'low': float(r['low']),
                        'close': float(r['close']),
                        'volume': int(r['volume'])
                    })
                logger.info(f"成功自本地快取檔案 {os.path.basename(latest_cache)} 載入 {len(self.history_1m)} 根真實 1M K 線歷史數據！")

                # [FIX] 補拉「快取最後一筆」到「現在」這段缺口。原本這裡完全不會
                # 檢查快取新不新，導致 trend_5m 這類結構判斷可能一路繼承一份
                # 放了好幾天的舊快取所建立的狀態，跟當下市況完全脫節。
                if self.api is not None:
                    self._backfill_history_gap()
                else:
                    last_ts = self.history_1m[-1]['ts'] if self.history_1m else None
                    if last_ts is not None:
                        gap = datetime.datetime.now() - last_ts
                        if gap > datetime.timedelta(hours=1):
                            logger.warning(
                                f"⚠️ 快取最後一筆資料時間為 {last_ts}（距今 {gap}），"
                                f"但目前沒有已登入的 Shioaji API 可以補拉缺口"
                                f"（mock 模式或尚未登入）。結構判斷可能繼承過期狀態，請留意。"
                            )
                return
            except Exception as e:
                logger.warning(f"嘗試自本地快取加載數據時失敗: {str(e)}，將改採隨機數據生成...")
        
        # 2. 隨機生成數據 (Fallback 或者是 mock 模式)
        np.random.seed(42)
        base_price = 20000.0
        now = datetime.datetime.now()
        
        # 預先生成 400 根 1M K 線 (約 80 根 5M K 線，足夠建立穩固的 Swing 結構)
        for i in range(400):
            ts = now - datetime.timedelta(minutes=400 - i)
            # 隨機生成 K 線
            o = base_price + np.random.normal(0, 5.0)
            c = o + np.random.normal(0, 5.0)
            h = max(o, c) + max(0, np.random.exponential(2.0))
            l = min(o, c) - max(0, np.random.exponential(2.0))
            vol = np.random.randint(200, 1000)
            
            # 偶爾注入一些波動，人為製造 Swing 突破點
            if i % 80 == 40: 
                l -= 30.0
            if i % 80 == 70: 
                h += 30.0
                
            self.history_1m.append({
                'ts': ts,
                'open': round(o, 1),
                'high': round(h, 1),
                'low': round(l, 1),
                'close': round(c, 1),
                'volume': vol
            })
            base_price = c
        logger.info(f"初始模擬歷史數據載入完畢，共 {len(self.history_1m)} 根 K 線。")

    def _resolve_contract(self, api, symbol: str = "TXFR1"):
        """安全取得 Shioaji 期貨合約物件，相容新版字典式 .get() 與舊版屬性存取介面。"""
        if api is None or not hasattr(api, "Contracts"):
            return None

        futures = getattr(api.Contracts, "Futures", None)
        if futures is None:
            return None

        # 1. 優先嘗試新版字典式介面：api.Contracts.Futures.get("TXF").get(symbol)
        if hasattr(futures, "get"):
            group_keys = []
            if len(symbol) >= 3:
                group_keys.append(symbol[:3])
            if "TXF" not in group_keys:
                group_keys.append("TXF")

            for gk in group_keys:
                try:
                    grp = futures.get(gk)
                    if grp is not None:
                        if hasattr(grp, "get"):
                            c = grp.get(symbol)
                            if c is not None:
                                return c
                        try:
                            c = grp[symbol]
                            if c is not None:
                                return c
                        except (KeyError, TypeError, IndexError):
                            pass
                except Exception:
                    pass

            # 2. 嘗試新版直取代碼：Futures.get(symbol)
            try:
                c = futures.get(symbol)
                if c is not None:
                    return c
            except Exception:
                pass

        # 3. 嘗試舊版屬性式存取：api.Contracts.Futures.TXF
        try:
            txf_attr = getattr(futures, "TXF", None)
            if txf_attr is not None:
                try:
                    return txf_attr[symbol]
                except (KeyError, TypeError, IndexError):
                    pass
                c = getattr(txf_attr, symbol, None)
                if c is not None:
                    return c
        except Exception:
            pass

        # 4. 嘗試直接索引 Futures[symbol]
        try:
            return futures[symbol]
        except (KeyError, TypeError, IndexError, Exception):
            pass

        return None

    def _backfill_history_gap(self, max_backfill_days: int = 5):
        """用已登入的 self.api，把 history_1m 最後一筆到現在這段缺口補上，
        並把合併後的結果寫回滾動快取檔，避免下次開機缺口又從頭累積。

        Args:
            max_backfill_days: 缺口安全上限（交易日曆天數）。超過就只回補最近
                這麼多天，避免開機時卡在一次拉很多天的歷史資料，或觸發 API 限流。
        """
        if not self.history_1m:
            return
        last_ts = self.history_1m[-1]['ts']
        now = datetime.datetime.now()
        gap = now - last_ts
        if gap <= datetime.timedelta(minutes=2):
            logger.info("快取資料已經夠新，不需要補拉缺口。")
            return

        fetch_start = last_ts + datetime.timedelta(minutes=1)
        max_start = now - datetime.timedelta(days=max_backfill_days)
        if fetch_start < max_start:
            logger.warning(
                f"⚠️ 快取缺口長達 {gap}，超過安全上限 {max_backfill_days} 天，"
                f"只回補最近 {max_backfill_days} 天，避免開機卡太久或觸發 API 限流。"
            )
            fetch_start = max_start

        try:
            contract = self._resolve_contract(self.api, "TXFR1")
            if contract is None:
                logger.warning("補拉缺口時找不到 TXFR1 合約，略過，沿用現有快取。")
                return

            start_str = fetch_start.strftime("%Y-%m-%d")
            end_str = now.strftime("%Y-%m-%d")
            logger.info(f"🔄 偵測到快取缺口（最後資料：{last_ts}），正在用 Shioaji API 補拉 {start_str} ~ {end_str} 的 1M K 線...")

            kbars = self.api.kbars(contract=contract, start=start_str, end=end_str)
            if not kbars or len(kbars.ts) == 0:
                logger.warning("補拉區間內 Shioaji 未回傳任何資料（可能為非交易時段），沿用現有快取。")
                return

            df_new = pd.DataFrame({**kbars})
            df_new['ts'] = pd.to_datetime(df_new['ts'])
            df_new = df_new.rename(columns={
                'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'
            })
            df_new = df_new[['ts', 'open', 'high', 'low', 'close', 'volume']]
            df_new = df_new[df_new['ts'] > last_ts]

            if df_new.empty:
                logger.info("補拉結果跟既有快取重疊，沒有新資料需要接上。")
                return

            for _, r in df_new.iterrows():
                self.history_1m.append({
                    'ts': r['ts'],
                    'open': float(r['open']),
                    'high': float(r['high']),
                    'low': float(r['low']),
                    'close': float(r['close']),
                    'volume': int(r['volume'])
                })
            # 只保留最後 1000 根，維持跟原本 _init_history 一致的窗口大小
            self.history_1m = self.history_1m[-1000:]

            logger.info(
                f"✅ 補拉完成，接上 {len(df_new)} 根新K線，"
                f"history_1m 目前共 {len(self.history_1m)} 根（最新：{self.history_1m[-1]['ts']}）。"
            )

            # 寫回滾動快取檔，避免下次開機缺口又從頭累積
            self._save_rolling_cache()

        except Exception as e:
            logger.warning(f"補拉快取缺口時發生例外：{str(e)}，沿用現有快取繼續運行。")

    def _save_rolling_cache(self):
        """把目前 history_1m 寫回固定檔名的滾動快取，供下次開機直接沿用/繼續補。"""
        if not self.history_1m:
            return
        try:
            from smc_trader.config import DATA_CACHE_DIR
            os.makedirs(DATA_CACHE_DIR, exist_ok=True)
            cache_file = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_latest.csv")
            df = pd.DataFrame(self.history_1m)
            df.to_csv(cache_file, index=False)
            logger.info(f"💾 已將最新歷史資料（共 {len(self.history_1m)} 根）寫回滾動快取：{cache_file}")
        except Exception as e:
            logger.warning(f"寫回滾動快取失敗：{str(e)}")

    def _is_txf_trading_time(self, dt: Optional[datetime.datetime] = None) -> bool:
        """判斷目前時間是否為台指期（TXF）撮合交易時段。
        
        時段劃分：
        - 日盤：週一至週五 08:45 ~ 13:45
        - 夜盤前半：週一至週五 15:00 ~ 23:59:59
        - 夜盤後半：週二至週六 00:00 ~ 05:00 (週一凌晨無夜盤)
        - 休市：晨間 05:00~08:45 (清算維護)、午後 13:45~15:00、週末 (週六05:00 ~ 週一08:45)
        """
        if dt is None:
            dt = datetime.datetime.now()
        weekday = dt.weekday()  # 0=週一, 4=週五, 5=週六, 6=週日
        hm = (dt.hour, dt.minute)

        # 週日整天休市
        if weekday == 6:
            return False

        # 週六：僅 00:00 ~ 05:00 延續週五夜盤
        if weekday == 5:
            return hm < (5, 0)

        # 週一：凌晨無夜盤，從 08:45 開始日盤
        if weekday == 0:
            if (8, 45) <= hm < (13, 45):
                return True
            if hm >= (15, 0):
                return True
            return False

        # 週二至週五：00:00~05:00 (前一日夜盤), 08:45~13:45 (日盤), 15:00~24:00 (夜盤)
        if hm < (5, 0):
            return True
        if (8, 45) <= hm < (13, 45):
            return True
        if hm >= (15, 0):
            return True

        return False

    def _safe_logout(self):
        """安全登出 Shioaji API，忽略 Session 已中斷或不存在的錯誤"""
        if self.api is not None:
            try:
                self.api.logout()
            except Exception:
                pass

    def _setup_shioaji_connection(self, is_reconnect: bool = False):
        """初始化或重新建立 Shioaji 連線、登入、綁定回報與行情訂閱。"""
        if not self.api_key or not self.secret_key:
            raise ValueError("Shioaji 登入資訊不足，請設定 api_key 與 secret_key")

        if is_reconnect:
            logger.info(f"{C_CYAN}正在自動重新連線 Shioaji API...{C_RESET}")
            self._safe_logout()
        else:
            logger.info(f"{C_CYAN}正在登入 Shioaji API 進行實時監控...{C_RESET}")

        api = sj.Shioaji(simulation=SHIOAJI_SIMULATION)
        api.login(api_key=self.api_key, secret_key=self.secret_key, receive_window=60000)
        logger.info(f"{C_GREEN}登入成功！正在取得台指期近月合約...{C_RESET}")

        # 註冊委託/成交回報監聽
        api.set_order_callback(self._on_order_callback)

        contract = self._resolve_contract(api, "TXFR1")
        if contract is None:
            raise ValueError("找不到 TXFR1 期貨合約")

        self.api = api
        self.contract = contract

        @api.on_tick_fop_v1()
        def on_tick(exchange, tick):
            try:
                price = float(tick.close)
                vol = int(tick.volume)
                dt = tick.datetime  # 格式通常為 datetime 物件
                self._process_new_tick(price, vol, dt)
            except Exception as e:
                logger.exception(f"處理即時 Tick 時發生例外，本筆 tick 已略過: {e}")

        api.quote.subscribe(contract, quote_type=sj.QuoteType.Tick)
        self.last_tick_time = datetime.datetime.now()

        if not is_reconnect:
            self._init_history()
            logger.info(f"{C_GREEN}訂閱商品: {contract.code} - {contract.name}{C_RESET}")
            logger.info(f"{C_YELLOW}開始接收即時報價，按下 Ctrl+C 結束監控。{C_RESET}")
            logger.info("=" * 60)
            logger.info(f"{C_GREEN}訂閱成功！正在進行初始 SMC 結構運算...{C_RESET}")
            try:
                self._analyze_and_print_state(trigger_actions=False)
            except Exception as e:
                logger.warning(f"初始 SMC 運算提醒: {str(e)}")
        else:
            logger.info(f"🔄 正在補拉斷線期間的歷史 K 線缺口...")
            try:
                self._backfill_history_gap()
            except Exception as gap_err:
                logger.warning(f"重連補拉缺口提醒: {gap_err}")
            try:
                self._analyze_and_print_state(trigger_actions=False)
            except Exception as e:
                logger.warning(f"重連 SMC 運算提醒: {str(e)}")
            logger.info(f"{C_GREEN}✅ Shioaji 重連完成！已恢復即時報價監聽。{C_RESET}")

    def _place_shioaji_order_with_retry(self, order, purpose: str = "委託"):
        """安全送出 Shioaji 委託，若遇 401 / Token is expired / Session error 自動重新登入並重試一次。"""
        if self.api is None or self.contract is None:
            raise RuntimeError("Shioaji API 或合約尚未初始化")

        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                trade = self.api.place_order(self.contract, order)
                return trade
            except Exception as e:
                err_str = str(e)
                is_auth_error = any(kw in err_str for kw in [
                    "401", "Token is expired", "Session error", "SessionNotEstablished",
                    "NotReady", "Connection reset", "Broken pipe"
                ])
                if is_auth_error and attempt < max_attempts:
                    logger.warning(
                        f"⚠️ [Shioaji 下單攔截] {purpose} 送出時發生認證/連線異常 ({err_str})，"
                        f"正在自動重新登入並刷新 Token (第 {attempt} 次重試)..."
                    )
                    try:
                        self._setup_shioaji_connection(is_reconnect=True)
                        continue
                    except Exception as relogin_err:
                        logger.error(f"❌ 緊急重新登入失敗: {relogin_err}")
                        raise
                else:
                    raise

    def run(self):
        """啟動監控"""
        try:
            if self.mode == "shioaji":
                try:
                    self._run_shioaji()
                except KeyboardInterrupt:
                    logger.info("監控已手動終止。")
                    return
                except Exception as e:
                    logger.error(f"Shioaji 真實監控啟動失敗: {str(e)}")
                    logger.warning(f"將自動轉為模擬即時監控模式運行。")
                    self.mode = "mock"

            if self.mode == "mock":
                try:
                    self._run_mock()
                except KeyboardInterrupt:
                    logger.info("模擬監控已手動終止。")
                    return
        finally:
            self._save_rolling_cache()
            self._safe_logout()

    def _run_shioaji(self):
        """使用 Shioaji API 真實訂閱台指期監控"""
        self._setup_shioaji_connection(is_reconnect=False)

        # 保持執行，監控即時報價與連線健康度
        RECONNECT_TIMEOUT_SECONDS = 90  # 交易時段超過 90 秒無 tick 即判定斷線重連
        MARKET_CLOSED_LOG_INTERVAL = 300  # 非交易時段每 5 分鐘印一次待機日誌
        last_closed_notice_time = 0.0
        reconnect_cooldown_until = 0.0
        consecutive_reconnect_failures = 0

        try:
            while True:
                time.sleep(1)
                now = datetime.datetime.now()
                is_trading = self._is_txf_trading_time(now)

                if self.last_tick_time is not None:
                    idle = (now - self.last_tick_time).total_seconds()
                else:
                    idle = 0.0

                if is_trading:
                    # 交易時段：檢查是否逾時無報價
                    if idle >= RECONNECT_TIMEOUT_SECONDS:
                        current_ts = time.time()
                        if current_ts >= reconnect_cooldown_until:
                            logger.warning(
                                f"⚠️ [連線中斷警報] 目前為台指期交易時段，但已 {int(idle)} 秒未收到即時報價！"
                                f"判定行情連線中斷或 Token 已過期，啟動自動重連與補拉缺口機制..."
                            )
                            try:
                                self._setup_shioaji_connection(is_reconnect=True)
                                consecutive_reconnect_failures = 0
                                reconnect_cooldown_until = current_ts + 30.0
                            except Exception as rec_err:
                                consecutive_reconnect_failures += 1
                                wait_sec = min(30 * consecutive_reconnect_failures, 180)
                                reconnect_cooldown_until = current_ts + wait_sec
                                logger.error(
                                    f"❌ 自動重連失敗 (連續第 {consecutive_reconnect_failures} 次): {rec_err}，"
                                    f"將於 {wait_sec} 秒後再次嘗試重連..."
                                )
                else:
                    # 非交易時段（休市 / 維護）：正常待機
                    current_ts = time.time()
                    if current_ts - last_closed_notice_time >= MARKET_CLOSED_LOG_INTERVAL:
                        logger.info(f"🌙 [非交易時段待機中] 台指期目前休市或盤後維護中，等待開盤...")
                        last_closed_notice_time = current_ts

        except KeyboardInterrupt:
            raise

    def _on_order_callback(self, stat: Any, msg: dict):
        """處理 Shioaji 委託與成交回報"""
        try:
            # [FIX] 原本寫的是 `sj.OrderState.TDeal`，但 Shioaji SDK 的 OrderState
            # 只有 StockOrder / StockDeal / FuturesOrder / FuturesDeal 四種成員，
            # 根本沒有 TDeal，一執行就丟 AttributeError（被下面的 except 悄悄吃掉，
            # 只留一行 error log）。期貨成交要用 FuturesDeal，這正是
            # 「平倉戰報那個 Telegram 群組完全沒訊息」的 root cause：
            # 每一筆真實成交回報都在這裡失敗，_process_settlement_deal 從未被呼叫過。
            futures_deal = getattr(sc, 'OrderState', None) and sc.OrderState.FuturesDeal
            if stat == futures_deal or getattr(stat, 'name', '') == 'FuturesDeal':
                action = msg.get('action')
                price = msg.get('price')
                qty = msg.get('quantity')
                print()  # 換行，避免與即時報價的 \r 衝撞
                logger.info(f"⚡ [成交回報] Action: {action}, 價格: {price}, 口數: {qty}")
                
                pos = self.active_position
                if not pos:
                    return
                
                # Entry and add-on orders may fill in multiple pieces. Keep a
                # quantity-weighted basis so realized PnL reflects all executions.
                if 'pending_close' not in pos:
                    fill_qty = int(qty)
                    pos['entry_filled_lots'] = pos.get('entry_filled_lots', 0) + fill_qty
                    pos['entry_fill_value'] = pos.get('entry_fill_value', 0.0) + float(price) * fill_qty
                    if pos['entry_filled_lots']:
                        pos['real_entry_price'] = pos['entry_fill_value'] / pos['entry_filled_lots']

                if 'pending_close' not in pos and not pos.get('entry_notice_sent', False):
                    pos['entry_notice_sent'] = True
                    # Send one open report on the first actual fill.
                    direction = pos.get('direction', 'UNKNOWN')
                    dir_label = "多單市價買" if direction == "LONG" else "空單市價賣"
                    dt_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    e_int = int(round(float(price)))
                    sl_int = int(round(pos.get('sl', 0)))
                    tp_int = int(round(pos.get('tp1', 0)))
                    lots = pos.get('lots', 2)
                    
                    open_msg = (
                        f"🆕 <b>[SMC 真實開倉戰報]</b>\n"
                        f"━━━━━━━━━━━━━━━━━━\n"
                        f"<b>成交時間</b>：{dt_str}\n"
                        f"<b>交易方向</b>：{direction} ({dir_label})\n"
                        f"<b>成交價格</b>：<code>{e_int}</code>\n"
                        f"<b>設定 SL</b>：<code>{sl_int}</code>｜<b>目標 TP1</b>：<code>{tp_int}</code>\n"
                        f"<b>持倉部位</b>：{lots} 口"
                    )
                    send_telegram_notification(open_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
                
                # 若有正在等待的平倉單
                if 'pending_close' in pos:
                    close_info = pos['pending_close']
                    exit_price = float(price)
                    close_lots = int(qty)
                    
                    close_info['filled_lots'] = close_info.get('filled_lots', 0) + close_lots
                    close_info['total_value'] = close_info.get('total_value', 0.0) + exit_price * close_lots
                    
                    # 若已全數成交
                    if close_info['filled_lots'] >= close_info['req_lots']:
                        avg_exit = close_info['total_value'] / close_info['filled_lots']
                        self._process_settlement_deal(avg_exit, close_info)
                        del pos['pending_close']
        except Exception as e:
            logger.error(f"處理成交回報失敗: {e}")

    def _process_settlement_deal(self, exit_price: float, close_info: dict):
        """處理平倉完全成交後的損益計算與 Telegram 通知"""
        pos = self.active_position
        if not pos: return
        
        dt_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        dir_label = "多單 (LONG)" if pos['direction'] == 'LONG' else "空單 (SHORT)"
        entry_p = pos.get('real_entry_price', pos['entry_price'])
        req_lots = close_info['req_lots']
        stage_type = close_info['stage_type'] # 'SL', 'TP1', 'FINAL', 'REVERSE'
        reason = close_info['reason']
        
        net_pts, net_pnl = self._calc_pnl(entry_p, exit_price, pos['direction'], req_lots)
        
        # 將本次淨損益累計到本地餘額暫存檔
        self._update_balance(net_pnl)
        balance_str = f"{self._get_balance():+,.0f} NTD"
                
        # 根據階段發送對應戰報
        if stage_type == 'SL' or stage_type == 'SL1':
            stage_name = "停損出場" if stage_type == 'SL' else "分批停損 (SL1)"
            msg = (
                f"🛑 <b>[SMC 真實平倉戰報 - {stage_name}]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期近月 (TXFR1)\n"
                f"<b>交易方向</b>：{dir_label}\n"
                f"<b>平倉時間</b>：{dt_str}\n"
                f"<b>平倉原因</b>：{reason}\n\n"
                f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
                f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
                f"<b>平倉部位</b>：{req_lots} 口\n"
                f"<b>本次盈虧</b>：<code>{net_pnl:+,.0f} NTD</code> ({net_pts:+.1f} 點)\n\n"
                f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
            )
            logger.signal(f"平倉戰報 ({stage_name}): {net_pnl:+,.0f} NTD")
            send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
            
            if stage_type == 'SL1':
                pos['pnl_stage1'] = pos.get('pnl_stage1', 0.0) + net_pnl
                pos['remaining_lots'] = pos.get('lots', 2) - req_lots
                self._remove_closed_entry_basis(pos, entry_p, req_lots)
            else:
                if 'pending_new_order' in pos:
                    new_ord = pos.pop('pending_new_order')
                    self.active_position = None
                    logger.info(f"🚀 [接力開倉] 停損平倉結算完成，送出等待中的 {new_ord['direction']} 新倉")
                    self._place_simulated_2stage_order(
                        new_ord['direction'], new_ord['entry_price'], new_ord['sl_price'],
                        new_ord['tp1_price'], signal_level=new_ord['signal_level'],
                        lots=new_ord['lots'], sl2_price=new_ord.get('sl2_price')
                    )
                else:
                    self.active_position = None
            
        elif stage_type == 'TP1':
            pos['stage'] = 2
            # Use the execution-weighted basis. Add-on fills can materially move
            # the true break-even level away from the original signal price.
            pos['sl'] = pos.get('real_entry_price', pos['entry_price'])
            pos['pnl_stage1'] = net_pnl
            pos['remaining_lots'] = pos.get('lots', 2) - req_lots
            self._remove_closed_entry_basis(pos, entry_p, req_lots)
            
            msg = (
                f"🎉 <b>[SMC 真實平倉戰報 - 部分停利]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期近月 (TXFR1)\n"
                f"<b>交易方向</b>：{dir_label}\n"
                f"<b>平倉時間</b>：{dt_str}\n"
                f"<b>平倉原因</b>：{reason}\n\n"
                f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
                f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
                f"<b>平倉部位</b>：{req_lots} 口 (落袋為安)\n"
                f"<b>本次盈虧</b>：<code>{net_pnl:+,.0f} NTD</code>\n\n"
                f"🛡️ <b>風控狀態</b>：剩餘 {pos['remaining_lots']} 口停損已移至保本\n"
                f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
            )
            logger.signal(f"平倉戰報 (TP1): {net_pnl:+,.0f} NTD")
            send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
            
        elif stage_type == 'FINAL' or stage_type == 'REVERSE':
            tot_pnl = pos.get('pnl_stage1', 0.0) + net_pnl
            msg = (
                f"🎯 <b>[SMC 真實平倉戰報 - 最終結算]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期近月 (TXFR1)\n"
                f"<b>交易方向</b>：{dir_label}\n"
                f"<b>平倉時間</b>：{dt_str}\n"
                f"<b>平倉原因</b>：{reason}\n\n"
                f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
                f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
                f"<b>平倉部位</b>：{req_lots} 口 (剩餘全部)\n"
                f"<b>後半段損益</b>：<code>{net_pnl:+,.0f} NTD</code>\n\n"
                f"🏆 <b>該單總損益</b>：<code>{tot_pnl:+,.0f} NTD</code>\n"
                f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
            )
            logger.signal(f"平倉戰報 (最終): {tot_pnl:+,.0f} NTD")
            send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
            
            if stage_type == 'REVERSE' and 'pending_reverse_order' in pos:
                rev = pos.pop('pending_reverse_order')
                if 'pending_new_order' in pos:
                    # [FIX] 邊界情況：反手平倉還在等成交回報時，又冒出第三個訊號被排進
                    # pending_new_order。反手優先執行，這筆排隊單目前沒有地方接手，
                    # 至少要留下明確記錄，不要讓它悄悄消失、事後完全查不出發生過什麼事。
                    dropped = pos.pop('pending_new_order')
                    logger.warning(f"⚠️ 反手平倉完成，但同時有一筆排隊中的訊號（{dropped['direction']} @ {dropped['entry_price']}）因為反手優先執行而被捨棄，未進場。")
                self.active_position = None
                logger.info(f"🔄 [反手開倉] 平倉結算完成，送出 {rev['direction']} 1 口新倉")
                # TODO: 真實環境若平倉確認延遲，建議在此用最新價格(current_price)再檢查一次是否跳空超過 300 點
                self._place_simulated_2stage_order(
                    rev['direction'], rev['entry_price'], rev['sl_price'],
                    rev['tp1_price'], signal_level=2,
                    lots=1, sl2_price=rev.get('sl2_price')
                )
            elif stage_type == 'FINAL' and 'pending_new_order' in pos:
                new_ord = pos.pop('pending_new_order')
                self.active_position = None
                logger.info(f"🚀 [接力開倉] 最終平倉結算完成，送出等待中的 {new_ord['direction']} 新倉")
                # TODO: 真實環境若平倉確認延遲，建議在此用最新價格(current_price)再檢查一次是否跳空超過 300 點
                self._place_simulated_2stage_order(
                    new_ord['direction'], new_ord['entry_price'], new_ord['sl_price'],
                    new_ord['tp1_price'], signal_level=new_ord['signal_level'],
                    lots=new_ord['lots'], sl2_price=new_ord.get('sl2_price')
                )
            elif stage_type == 'FINAL' or (stage_type == 'REVERSE' and 'pending_reverse_order' not in pos):
                self.active_position = None

    def _run_mock(self):
        """模擬實時監控"""
        logger.info(f"{C_CYAN}啟動模擬實時監控 (1M K線加速為每 10 秒一根)...{C_RESET}")
        logger.info(f"{C_YELLOW}開始接收模擬報價，按下 Ctrl+C 結束監控。{C_RESET}")
        logger.info("=" * 70)
        
        last_price = self.history_1m[-1]['close'] if self.history_1m else 20000.0
        
        try:
            while True:
                # 模擬 Tick 更新 (每 2 秒一次)
                dt = datetime.datetime.now()
                # 隨機產生 Tick 價格
                tick_change = np.random.normal(0, 2.0)
                price = round(last_price + tick_change, 1)
                vol = np.random.randint(10, 50)
                
                self._process_new_tick(price, vol, dt)
                
                last_price = price
                time.sleep(2)
                
        except KeyboardInterrupt:
            logger.info(f"模擬監控已手動終止。")

    def _process_new_tick(self, price: float, vol: int, dt: Any):
        """處理傳入的即時報價並合建成 K 線"""
        # 確保 dt 統一轉為 datetime 物件
        if isinstance(dt, str):
            dt = pd.to_datetime(dt).to_pydatetime()
        elif hasattr(dt, 'to_pydatetime'):
            dt = dt.to_pydatetime()
        elif not isinstance(dt, datetime.datetime):
            dt = datetime.datetime.now()
            
        # 去除時區屬性以利安全計算時間差
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)

        # 處理輕量級的 mock 限價單撮合
        if self.mode == "mock" and getattr(self, 'mock_pending_order', None) is not None:
            o = self.mock_pending_order
            if (o['direction'] == 'LONG' and price <= o['entry_price']) or \
               (o['direction'] == 'SHORT' and price >= o['entry_price']):
                self.active_position = o
                self.mock_pending_order = None
                logger.info(f"✅ [Mock Limit] 限價單已觸發成交: {o['direction']} @ {o['entry_price']}")

        # 供主迴圈健康檢查使用：只要有進到這裡就代表確實收到報價
        self.last_tick_time = datetime.datetime.now()

        # 過濾非交易時段的盤後試撮報價 (13:45 ~ 14:59:59 與 05:00 ~ 08:44:59)
        t = dt.time()
        if (datetime.time(13, 45) <= t < datetime.time(15, 0)) or (datetime.time(5, 0) <= t < datetime.time(8, 45)):
            # 盤後試撮期間不處理任何 tick，避免錯誤觸發訊號或平倉
            return

        # [FIX] 防止斷線重連或延遲補送時，收到「時間戳早於目前這根K棒起始時間」的
        # 亂序 tick。若不擋掉，append 進 history_1m 後 ts 不再單調遞增，
        # 之後 _analyze_and_print_state() 裡的 df_1m.resample(on='ts') 會直接
        # 拋出 ValueError（而這個例外目前只在 on_tick 內被記錄、不會讓程式當掉，
        # 但該筆之後的分析會整個失敗）。
        if self.current_bar_1m is not None and dt < self.current_bar_1m['ts']:
            logger.warning(f"⚠️ 收到時間倒退的 tick（{dt.strftime('%H:%M:%S.%f')} 早於目前 K 線 {self.current_bar_1m['ts'].strftime('%H:%M:%S.%f')}），已略過。")
            return

        # 模擬模式下，1M K 線加速為 10 秒
        time_step = 10 if self.mode == "mock" else 60
        
        # 判定是否需要換新的一根 K 線
        if self.current_bar_1m is None:
            self.current_bar_1m = {
                'ts': dt,
                'open': price,
                'high': price,
                'low': price,
                'close': price,
                'volume': vol
            }
            logger.info(f"⚡ [開始新 K 線] {dt.strftime('%H:%M:%S')} | 成交價: {C_BOLD}{price}{C_RESET} | 量: {vol}")
        else:
            cb = self.current_bar_1m
            # 檢查時間差是否達到一個 K 線週期 (60秒或分鐘換棒)
            time_diff = (dt - cb['ts']).total_seconds()
            
            # 若已經跨到新的一分鐘 (例如 19:32 跨到 19:33) 或滿 60 秒
            is_new_minute = (dt.minute != cb['ts'].minute) or (time_diff >= time_step)
            
            if not is_new_minute:
                # 更新當前 K 線
                cb['high'] = max(cb['high'], price)
                cb['low'] = min(cb['low'], price)
                cb['close'] = price
                cb['volume'] += vol
                # 印出即時報價滾動 log
                ts_str = dt.strftime('%H:%M:%S')
                print(f"\r⚡ [即時報價] {ts_str} | 現價: {price:.1f} | 單量: {vol} | K線 (高:{cb['high']:.1f} 低:{cb['low']:.1f})", end="", flush=True)
            else:
                print("\n") # 換行
                # 將當前 K 線歸檔到歷史中
                self.history_1m.append(cb)
                if len(self.history_1m) > 2000:
                    self.history_1m.pop(0)
                
                # 開啟新的一根 K 線
                self.current_bar_1m = {
                    'ts': dt,
                    'open': price,
                    'high': price,
                    'low': price,
                    'close': price,
                    'volume': vol
                }
                
                # 換棒時，進行最新 SMC 特徵檢測並輸出螢幕與 Telegram！
                self._analyze_and_print_state()

    def _analyze_and_print_state(self, trigger_actions: bool = True):
        """對當前歷史 K 線數據進行 SMC 特徵辨識，並精美輸出

        Args:
            trigger_actions: 是否允許本次分析觸發持倉結算、Telegram 訊號通知與模擬下單。
                訂閱成功後、尚未收到任何真實 tick 前的「初始結構運算」應傳入 False，
                因為那時 history_1m 只有啟動時載入的舊快取資料，不該被當成即時訊號來源。
        """
        df_1m = pd.DataFrame(self.history_1m)
        
        rule = '50s' if self.mode == "mock" else '5min'
        df_5m = df_1m.resample(rule, on='ts').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna().reset_index()

        # 特徵檢測
        df_5m_proc = self.detector.process_5m_structure(df_5m)
        df_1m_proc = self.detector.process_1m_signals(df_1m, df_5m_proc)

        # 取得最後一根 K 線的狀態與指標
        last_bar = df_1m_proc.iloc[-1]
        ts_str = last_bar['ts'].strftime('%H:%M:%S')
        price = last_bar['close']
        trend_5m = last_bar['trend_5m']

        # 即時追蹤持倉是否平倉並發送 Telegram 戰報（初始運算不觸發）
        if trigger_actions:
            self._check_position_settlement(last_bar)

        # 檢測是否有特殊信號
        has_signal = False
        signal_level = 0  # 1=Sweep, 2=MSS, 3=CISD（★ 星級）
        signal_tg_name = ""
        signal_str = f"{C_BOLD}無特殊信號{C_RESET}"
        
        if last_bar['sweep_low']:
            signal_str = f"{C_GREEN}{C_BOLD}★ [流動性掠奪] Sweep Low 形成！(買方防守){C_RESET}"
            signal_tg_name = "★ [流動性掠奪] Sweep Low 形成 (多頭訊號)！"
            has_signal = True
            signal_level = 1
        elif last_bar['sweep_high']:
            signal_str = f"{C_RED}{C_BOLD}★ [流動性掠奪] Sweep High 形成！(賣方防守){C_RESET}"
            signal_tg_name = "★ [流動性掠奪] Sweep High 形成 (空頭訊號)！"
            has_signal = True
            signal_level = 1
        elif last_bar['mss_bullish']:
            signal_str = f"{C_GREEN}{C_BOLD}★★ [結構轉換] MSS Bullish 確立！趨勢轉多{C_RESET}"
            signal_tg_name = "★★ [結構轉換] MSS Bullish 確立 (多頭訊號)！"
            has_signal = True
            signal_level = 2
        elif last_bar['mss_bearish']:
            signal_str = f"{C_RED}{C_BOLD}★★ [結構轉換] MSS Bearish 確立！趨勢轉空{C_RESET}"
            signal_tg_name = "★★ [結構轉換] MSS Bearish 確立 (空頭訊號)！"
            has_signal = True
            signal_level = 2
        elif last_bar['cisd_bullish']:
            signal_str = f"{C_GREEN}{C_BOLD}★★★ [價格交付改變] CISD Bullish 爆量突破對立 OB！{C_RESET}"
            signal_tg_name = "★★★ [價格交付改變] CISD Bullish 爆量突破 (多頭訊號)！"
            has_signal = True
            signal_level = 3
        elif last_bar['cisd_bearish']:
            signal_str = f"{C_RED}{C_BOLD}★★★ [價格交付改變] CISD Bearish 爆量跌破對立 OB！{C_RESET}"
            signal_tg_name = "★★★ [價格交付改變] CISD Bearish 爆量跌破 (空頭訊號)！"
            has_signal = True
            signal_level = 3

        # 取得當前 OB / FVG 區間
        bull_ob = f"[{last_bar['bullish_ob_low']} - {last_bar['bullish_ob_high']}]" if not np.isnan(last_bar['bullish_ob_low']) else "無"
        bear_ob = f"[{last_bar['bearish_ob_low']} - {last_bar['bearish_ob_high']}]" if not np.isnan(last_bar['bearish_ob_low']) else "無"
        
        bull_fvg = f"[{last_bar['bullish_fvg_low']} - {last_bar['bullish_fvg_high']}]" if not np.isnan(last_bar['bullish_fvg_low']) else "無"
        bear_fvg = f"[{last_bar['bearish_fvg_low']} - {last_bar['bearish_fvg_high']}]" if not np.isnan(last_bar['bearish_fvg_low']) else "無"

        # 輸出格式
        trend_color = C_GREEN if trend_5m == "BULLISH" else (C_RED if trend_5m == "BEARISH" else C_RESET)
        
        logger.info(f"[{ts_str}] 價格: {C_BOLD}{price}{C_RESET} | 大結構趨勢 (5M): {trend_color}{C_BOLD}{trend_5m}{C_RESET}")
        logger.info(f"       即時信號 : {signal_str}")
        logger.info(f"       多頭 OB  : {C_GREEN}{bull_ob}{C_RESET} | 空頭 OB  : {C_RED}{bear_ob}{C_RESET}")
        logger.info(f"       多頭 FVG : {C_GREEN}{bull_fvg}{C_RESET} | 空頭 FVG : {C_RED}{bear_fvg}{C_RESET}")
        logger.info("-" * 70)

        # 發送 Telegram 通知（初始運算只印出結構狀態，不觸發通知/下單）
        if has_signal and not trigger_actions:
            logger.info(f"       （初始結構運算偵測到訊號條件，但因使用舊快取資料，已略過通知與下單）")

        if has_signal and trigger_actions:
            dt_str = last_bar['ts'].strftime('%Y-%m-%d %H:%M:%S')
            # Position management continues all day, but new exposure must match
            # the documented 09:00–11:00 strategy window.
            bar_time = last_bar['ts'].time()
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second
            if self.time_filter and not (self.entry_start_sec <= bar_sec <= self.entry_end_sec):
                logger.info(
                    f"       🚫 [訊號過濾] 非進場時段 ({ENTRY_WINDOW_START}-{ENTRY_WINDOW_END})，略過新開倉/加碼"
                )
                return
            
            # 動態計算交易建議與進場、停損、二階段停利價格
            is_bullish_signal = "bullish" in signal_tg_name.lower() or "sweep low" in signal_tg_name.lower() or "mss bullish" in signal_tg_name.lower() or "cisd bullish" in signal_tg_name.lower()
            is_bearish_signal = "bearish" in signal_tg_name.lower() or "sweep high" in signal_tg_name.lower() or "mss bearish" in signal_tg_name.lower() or "cisd bearish" in signal_tg_name.lower()
            
            # 檢查過濾條件 (0.9x ATR 波動濾網)
            is_volatile = last_bar.get('is_volatile', True)

            # [FIX] 補上 backtester.py 裡本來就有、但 monitor.py 從第一版就漏掉的
            # 「5M 大趨勢對齊」關卡：多頭訊號（含1★ Sweep Low）只有在 trend_5m=="BULLISH"
            # 時才成立；空頭訊號只有在 trend_5m=="BEARISH" 時才成立。trend_5m=="NONE"
            # 時兩邊都不成立。這是 backtester.py 第121~125行、171~175行的邏輯，
            # 原本只用來顯示、從未真的擋過任何訊號執行。
            is_trend_aligned_bull = (trend_5m == "BULLISH")
            is_trend_aligned_bear = (trend_5m == "BEARISH")

            if is_volatile:
                if is_bullish_signal and not is_trend_aligned_bull:
                    logger.info(f"       🚫 [訊號過濾] 5M大趨勢未對齊 (trend_5m={trend_5m})，多頭訊號略過")
                    sh_val = last_bar.get('confirmed_swing_high', 'N/A')
                    br_val = last_bar.get('active_break_level', 'N/A')
                    logger.info(f"       💡 5M 轉多臨界點 (需突破前高): {sh_val} | 轉 None (漲破起跌頸線): {br_val}")
                elif is_bearish_signal and not is_trend_aligned_bear:
                    logger.info(f"       🚫 [訊號過濾] 5M大趨勢未對齊 (trend_5m={trend_5m})，空頭訊號略過")
                    sl_val = last_bar.get('confirmed_swing_low', 'N/A')
                    br_val = last_bar.get('active_break_level', 'N/A')
                    logger.info(f"       💡 5M 轉空臨界點 (需跌破前低): {sl_val} | 轉 None (跌破突破頸線): {br_val}")
                elif is_bullish_signal:
                    entry_price = price  # Combo #11: OB未失效即刻市價敲進
                    ob_low = last_bar['bullish_ob_low']
                    conf_sl = last_bar['leg_low_1m']
                    sl1_price, sl2_price = np.nan, np.nan
                    
                    if not np.isnan(ob_low):
                        sl1_price = ob_low
                        if not np.isnan(conf_sl) and conf_sl < ob_low:
                            sl2_price = conf_sl
                    elif not np.isnan(conf_sl):
                        sl1_price = conf_sl
                    else:
                        sl1_price = last_bar['low'] - 15.0
                    
                    if not np.isnan(entry_price) and not np.isnan(sl1_price) and price > sl1_price:
                        sl_points = entry_price - sl1_price
                        if sl_points <= 5.0:
                            sl1_price = entry_price - 20.0
                            sl_points = 20.0
                            
                        if sl_points > MAX_SL_POINTS:
                            sl1_price = entry_price - MAX_SL_POINTS
                            sl_points = MAX_SL_POINTS
                            sl2_price = np.nan # 放棄 SL2，因為 SL1 已經觸及最大停損極限
                        
                        # TP1 @ 3.0x RR (基於 SL1 距離計算)
                        tp1_price = entry_price + sl_points * 3.0
                        
                        logger.signal(f"訊號觸發，發送 Telegram 即時監控通知 (ID: {TELEGRAM_SIGNAL_CHAT_ID}): {signal_tg_name}")
                        self._handle_signal_action("LONG", signal_level, signal_tg_name, entry_price, sl1_price, tp1_price, price, dt_str, trend_5m, sl2_price)
                    else:
                        logger.info(f"       🚫 [訊號過濾] 多頭條件不足: entry_price={entry_price}, sl1_price={sl1_price}, 現價={price} (現價需大於SL)")
                        
                elif is_bearish_signal:
                    entry_price = price  # Combo #11: OB未失效即刻市價敲進
                    ob_high = last_bar['bearish_ob_high']
                    conf_sh = last_bar['leg_high_1m']
                    sl1_price, sl2_price = np.nan, np.nan
                    
                    if not np.isnan(ob_high):
                        sl1_price = ob_high
                        if not np.isnan(conf_sh) and conf_sh > ob_high:
                            sl2_price = conf_sh
                    elif not np.isnan(conf_sh):
                        sl1_price = conf_sh
                    else:
                        sl1_price = last_bar['high'] + 15.0
                    
                    if not np.isnan(entry_price) and not np.isnan(sl1_price) and price < sl1_price:
                        sl_points = sl1_price - entry_price
                        if sl_points <= 5.0:
                            sl1_price = entry_price + 20.0
                            sl_points = 20.0
                            
                        if sl_points > MAX_SL_POINTS:
                            sl1_price = entry_price + MAX_SL_POINTS
                            sl_points = MAX_SL_POINTS
                            sl2_price = np.nan # 放棄 SL2，因為 SL1 已經觸及最大停損極限
                        
                        # TP1 @ 3.0x RR 
                        tp1_price = entry_price - sl_points * 3.0
                        
                        logger.signal(f"訊號觸發，發送 Telegram 即時監控通知 (ID: {TELEGRAM_SIGNAL_CHAT_ID}): {signal_tg_name}")
                        self._handle_signal_action("SHORT", signal_level, signal_tg_name, entry_price, sl1_price, tp1_price, price, dt_str, trend_5m, sl2_price)
                    else:
                        logger.info(f"       🚫 [訊號過濾] 空頭條件不足: entry_price={entry_price}, sl1_price={sl1_price}, 現價={price} (現價需小於SL)")
            else:
                logger.info(f"       🚫 [訊號過濾] 波動率不足 (is_volatile=False)，略過本次訊號")

    def _handle_signal_action(self, direction: str, signal_level: int, signal_tg_name: str,
                               entry_price: float, sl_price: float, tp1_price: float,
                               price: float, dt_str: str, trend_5m: str, sl2_price: float = None):
        """
        依「目前持倉狀態」與「新訊號星級」決定動作：
        - 沒有持倉：正常開新倉（2 口 / 2 階段停利，維持原邏輯）
        - 已有持倉，且持倉是 1★ 訊號開的、本次新訊號是 2★：允許覆蓋
            - 同方向：加碼 1 口，套用新訊號的 SL/TP1
            - 反方向：先以目前市價強制平倉，再反向開 1 口新倉
        - 其他所有情況（含 3★ 想蓋 1★、任何訊號想蓋 2★/3★ 持倉）：
          已持倉就不開新倉，Telegram 顯示「已持倉不開新倉」
        """
        pos = self.active_position
        p_int = int(round(price))
        e_int = int(round(entry_price))
        sl_int = int(round(sl_price))
        tp_int = int(round(tp1_price))
        dir_label = "多單市價買" if direction == "LONG" else "空單市價賣"

        # 1. 無論如何，所有觸發的訊號都要純粹地推播到「訊號來源地」(SIGNAL_CHAT_ID)
        pure_signal_text = (
            f"觸發時間：{dt_str}\n"
            f"最新價格：{p_int}\n"
            f"大結構趨勢 (5M)：{trend_5m}\n"
            f"🚨 訊號類型：{signal_tg_name}\n"
        )
        if sl2_price is not None and not np.isnan(sl2_price):
            pure_signal_text += f"💡 {dir_label}：{e_int} | SL1：{sl_int} | SL2：{int(round(sl2_price))} | TP：{tp_int}"
        else:
            pure_signal_text += f"💡 {dir_label}：{e_int} | SL：{sl_int}  | TP：{tp_int}"
        send_telegram_notification(pure_signal_text, chat_id=TELEGRAM_SIGNAL_CHAT_ID)

        is_closing = False
        if pos and 'pending_close' in pos:
            if pos['pending_close']['stage_type'] in ['SL', 'FINAL', 'REVERSE']:
                is_closing = True

        if pos is None or is_closing:
            # 保護機制：若現價距離掛單價太遠（例如跳空造成），為避免 Shioaji 模擬交易所 bug（會直接以市價異常成交），略過下單
            if abs(price - entry_price) > 300:
                skip_msg = f"⏸️ [極端跳空過濾] 現價 {p_int} 距離理論邊界過遠（>300點），略過本次下單。"
                logger.info(skip_msg)
                send_telegram_notification(skip_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
                return
                
            if is_closing:
                # 舊單正在平倉中，為了避免 Race Condition，把新單放入等待列
                pos['pending_new_order'] = {
                    'direction': direction,
                    'entry_price': entry_price,
                    'sl_price': sl_price,
                    'tp1_price': tp1_price,
                    'signal_level': signal_level,
                    'sl2_price': sl2_price,
                    'lots': 2
                }
                logger.info(f"🔄 [排隊進場] 舊倉正在平倉中，已將 {signal_level}★ {direction} 新訊號加入等待列，待平倉完成後自動進場。")
            else:
                # 目前無持倉，正常開新倉
                self._place_simulated_2stage_order(direction, entry_price, sl_price, tp1_price, signal_level=signal_level, lots=2, sl2_price=sl2_price)
            return

        # 已有持倉：允許 2★ 以上之強訊號強制覆蓋（同向加碼，反向結算後新開）
        if signal_level >= 2:
            # [FIX] is_closing 只涵蓋「即將變成空手」的全額平倉；TP1/SL1 這種部分平倉
            # 還在等成交回報時，若這裡放行加碼/反手，會跟正在處理中的部分平倉單搶
            # 同一份 pos['lots'] 去改——平倉單當初送出的口數是照舊的 lots 算的，
            # 加碼在它成交前把 lots 改掉，回報回來時 remaining_lots 的算法就會對不上。
            # 這裡不排隊（部分平倉不會讓部位變空手，沒有「排隊等接力」的需要），
            # 單純略過這次覆蓋，等這筆部分平倉的回報處理完、pending_close 清空後，
            # 下一次訊號自然就能正常走加碼/反手。
            if 'pending_close' in pos:
                logger.info(f"⏸️ 持倉正在部分平倉中（{pos['pending_close']['stage_type']}，等待成交回報），偵測到 {signal_level}★ 新訊號但略過覆蓋，避免跟正在處理的部分平倉單口數對不上。")
                return
            if direction == pos['direction']:
                self._add_on_position(direction, signal_tg_name, entry_price, sl_price, tp1_price, dt_str, sl2_price)
            else:
                self._reverse_position(direction, signal_tg_name, entry_price, sl_price, tp1_price, dt_str, price, sl2_price)
            return

        # 其他所有情況：已持倉就不開新倉
        logger.info(f"⏸️ 已持倉中（{pos['direction']}／{pos.get('signal_level', '?')}★開倉），偵測到 {signal_level}★ 新訊號但不符合覆蓋條件，略過本次訊號。")
        skip_text = (
            f"觸發時間：{dt_str}\n"
            f"最新價格：{p_int}\n"
            f"🚨 訊號類型：{signal_tg_name}\n"
            f"⏸️ 已持倉不開新倉"
        )
        send_telegram_notification(skip_text, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def _add_on_position(self, direction: str, signal_tg_name: str, entry_price: float,
                          sl_price: float, tp1_price: float, dt_str: str, sl2_price: float = None):
        """2★ 訊號同方向覆蓋 1★ 持倉：加碼 1 口，套用新訊號的 SL/TP1。"""
        pos = self.active_position
        add_lots = 1

        was_stage2 = pos.get('stage') == 2
        if was_stage2:
            old_lots = pos.get('remaining_lots', pos.get('lots', 2))
        else:
            old_lots = pos.get('lots', 2)

        if old_lots + add_lots > MAX_POSITION_LOTS:
            logger.info(
                f"⏸️ [加碼上限] 目前 {old_lots} 口，達到最多 {MAX_POSITION_LOTS} 口，略過本次加碼訊號。"
            )
            return

        current_entry = pos.get('real_entry_price', pos['entry_price'])
        combined_entry = (current_entry * old_lots + entry_price * add_lots) / (old_lots + add_lots)
        combined_risk_points = abs(combined_entry - sl_price)
        if combined_risk_points > MAX_SL_POINTS:
            logger.info(
                f"⏸️ [加碼風險上限] 加碼後均價 {combined_entry:.1f} 到新停損 {sl_price:.1f}"
                f" 相差 {combined_risk_points:.1f} 點，超過 {MAX_SL_POINTS:.0f} 點，略過加碼。"
            )
            return

        if was_stage2:
            # Only reset the runner after the add-on passes the exposure checks.
            pos['stage'] = 1
            pos.pop('remaining_lots', None)

        new_lots = old_lots + add_lots
        preview_close = math.ceil(new_lots / 2)
        preview_remain = new_lots - preview_close

        e_int = int(round(entry_price))
        sl_int = int(round(sl_price))
        tp_int = int(round(tp1_price))

        logger.signal(f"🔼 [2★訊號加倉] {direction} 同方向加碼 {add_lots} 口（{old_lots}→{new_lots} 口），套用新 SL/TP1")

        pos['lots'] = new_lots
        pos['sl'] = sl_price
        if sl2_price is not None and not np.isnan(sl2_price):
            pos['sl2'] = sl2_price
        else:
            pos.pop('sl2', None)
        pos['sl1_hit'] = False
        pos['tp1'] = tp1_price
        pos['signal_level'] = 2  # 持倉升級為 2★

        sl_str = f"SL1: {sl_int} | SL2: {int(round(sl2_price))}" if sl2_price is not None and not np.isnan(sl2_price) else f"SL: {sl_int}"
        remain_note = f"下次 TP1 將平 {preview_close} 口、留 {preview_remain} 口續抱" if preview_remain > 0 else f"下次 TP1 將全部 {preview_close} 口出場"
        msg = (
            f"🔼 <b>[SMC 加倉通知 - 2★訊號覆蓋1★持倉]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>觸發時間</b>：{dt_str}\n"
            f"<b>訊號類型</b>：{signal_tg_name}\n"
            f"<b>加碼部位</b>：+{add_lots} 口（{old_lots} → {new_lots} 口）\n"
            f"<b>更新 </b>{sl_str}｜<b>更新 TP1</b>：<code>{tp_int}</code>\n"
            f"<b>停利規劃</b>：{remain_note}"
        )
        send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

        if self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.api.Order(
                    action=act,
                    price=0,
                    quantity=add_lots,
                    order_type=sj.OrderType.ROD,
                    price_type=sj.FuturesPriceType.MKT if hasattr(sj, 'FuturesPriceType') else sj.StockPriceType.MKT
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="加碼單")
                
                # 記錄此加碼單，供 Callback 配對
                if trade and trade.order:
                    # 由於尚未取得真實均價，先將 pending_trade 放進 active_position
                    if 'pending_trades' not in pos:
                        pos['pending_trades'] = []
                    pos['pending_trades'].append({
                        'trade': trade,
                        'purpose': 'add_on',
                        'req_lots': add_lots
                    })
                
                logger.signal(f"✅ [Shioaji 加碼下單成功] 交易單號等待回報...")
            except Exception as e:
                logger.error(f"❌ [Shioaji 加碼下單失敗]: {str(e)}")
        else:
            # 模擬模式：直接觸發加碼成交回報
            msg = {
                'action': 'Buy' if direction == "LONG" else 'Sell',
                'price': entry_price,
                'quantity': add_lots
            }
            deal_state = getattr(getattr(sc, 'OrderState', None), 'FuturesDeal', getattr(getattr(sj, 'OrderState', None), 'FuturesDeal', 10))
            self._on_order_callback(deal_state, msg)

    def _reverse_position(self, direction: str, signal_tg_name: str, entry_price: float,
                           sl_price: float, tp1_price: float, dt_str: str, price: float, sl2_price: float = None):
        """2★ 訊號反方向覆蓋 1★ 持倉：先以目前市價強制平倉舊部位，再反向開 1 口新倉。"""
        pos = self.active_position
        lots = pos.get('remaining_lots', pos.get('lots', 2)) if pos.get('stage') == 2 else pos.get('lots', 2)

        # 改用實際送單平倉，待成交後再反手
        pos['pending_reverse_order'] = {
            'direction': direction,
            'entry_price': entry_price,
            'sl_price': sl_price,
            'sl2_price': sl2_price,
            'tp1_price': tp1_price,
        }
        self._send_close_order(lots, 'REVERSE', f"🔄 偵測到反方向 2★ 訊號（{signal_tg_name}），強制平倉反手")

    def _place_simulated_2stage_order(self, direction: str, entry_price: float, sl_price: float,
                                       tp1_price: float, signal_level: int = 1, lots: int = 2, sl2_price: float = None):
        """透過 Shioaji 模擬環境自動送出限價進場與二階段分批停利委託

        Args:
            signal_level: 開倉訊號的星級（1=Sweep, 2=MSS, 3=CISD），記錄在持倉上供後續覆蓋規則判斷。
            lots: 下單口數，預設 2 口（標準 2 階段停利模型）；反向覆蓋開倉時為 1 口。
        """
        e_int = int(round(entry_price))
        sl_int = int(round(sl_price))
        tp_int = int(round(tp1_price))
        
        logger.info(f"🤖 [Shioaji 模擬下單觸發] 自動發起 {lots} 口小台 {direction} 委託 | 限價: {e_int}, SL: {sl_int}, TP1: {tp_int}")
        
        # 設定即時持倉追蹤 (二階段停利)
        pos_data = {
            'direction': direction,
            'entry_price': entry_price,
            'sl': sl_price,
            'sl2': sl2_price,
            'sl1_hit': False,
            'tp1': tp1_price,
            'stage': 1,
            'signal_level': signal_level,
            'lots': lots,
            'entry_filled_lots': 0,
            'entry_fill_value': 0.0,
            'entry_notice_sent': False,
        }
        
        if self.mode == "mock" and getattr(self, 'entry_mode', 'market') == 'limit':
            self.mock_pending_order = pos_data
            logger.info(f"⏸️ [Mock Limit] 限價單已加入模擬掛單佇列: {direction} @ {entry_price}")
        else:
            self.active_position = pos_data
        
        # [FIX] 原判斷式為 `hasattr(self, 'api') and ... and self.contract is None`：
        # self.api / self.contract 從未在別處被賦值，hasattr 永遠是 False，
        # 且就算賦值了，`self.contract is None` 這個條件邏輯也是反的
        # （應該是「有合約才下單」而不是「沒合約才下單」）。
        # 這裡改為 self.api / self.contract 已在 _run_shioaji() 中綁定，
        # 且合約存在時才真正送出委託。
        if self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.api.Order(
                    action=act,
                    price=0, # 市價單不指定價格
                    quantity=lots,  # 依 signal_level/覆蓋規則決定口數
                    order_type=sj.OrderType.ROD, # 市價單(MKT) 在 Shioaji 也可以搭配 ROD
                    price_type=sj.FuturesPriceType.MKT if hasattr(sj, 'FuturesPriceType') else sj.StockPriceType.MKT
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="進場單")
                
                if trade and trade.order:
                    if 'pending_trades' not in self.active_position:
                        self.active_position['pending_trades'] = []
                    self.active_position['pending_trades'].append({
                        'trade': trade,
                        'purpose': 'entry',
                        'req_lots': lots
                    })
                
                logger.signal(f"✅ [Shioaji 模擬帳戶進場委託已送出] 等待成交回報...")
            except Exception as e:
                logger.error(f"❌ [Shioaji 模擬帳戶下單失敗]: {str(e)}")
        else:
            # 模擬模式：直接觸發進場成交回報
            msg = {
                'action': 'Buy' if direction == "LONG" else 'Sell',
                'price': entry_price,
                'quantity': lots
            }
            deal_state = getattr(getattr(sc, 'OrderState', None), 'FuturesDeal', getattr(getattr(sj, 'OrderState', None), 'FuturesDeal', 10))
            self._on_order_callback(deal_state, msg)

    def _calc_pnl(self, entry_price: float, exit_price: float, direction: str, lots: int) -> "tuple[float, float]":
        """依成交價格與口數計算淨點數與淨損益(NTD)。

        [FIX] 舊版公式（`net_pts*50 - 100`）完全沒有依口數縮放，就算文字寫「2 口」，
        算出來的錢其實只等於 1 口的損益。這裡統一改用小台每口 50 NTD 點值，
        mock fill 依 config.py 的 SLIPPAGE_POINTS（單邊）估算來回滑價；券商回報價已含
        實際滑價，不重複扣除。手續費依 COMMISSION_FEE（單邊）換算來回成本，並按
        `lots` 縮放。
        """
        dir_mult = 1 if direction == 'LONG' else -1
        # Broker callback prices are actual fills, so their execution slippage is
        # already reflected in entry_price/exit_price. Only mock fills need the
        # configured synthetic slippage deduction.
        slippage_pts = 0.0 if self.api is not None and self.contract is not None else ROUNDTRIP_SLIPPAGE_PTS
        net_pts = (exit_price - entry_price) * dir_mult - slippage_pts
        net_pnl = net_pts * MINI_POINT_VALUE * lots - ROUNDTRIP_COMMISSION_PER_LOT * lots
        return net_pts, net_pnl

    @staticmethod
    def _remove_closed_entry_basis(pos: dict, entry_price: float, closed_lots: int) -> None:
        """Remove a partial exit from the tracked weighted-average open basis."""
        filled_lots = max(0, pos.get('entry_filled_lots', 0) - closed_lots)
        fill_value = max(0.0, pos.get('entry_fill_value', 0.0) - entry_price * closed_lots)
        pos['entry_filled_lots'] = filled_lots
        pos['entry_fill_value'] = fill_value
        if filled_lots:
            pos['real_entry_price'] = fill_value / filled_lots

    # ── 餘額暫存檔管理 ──
    def _init_balance_file(self):
        """初始化或載入餘額暫存檔"""
        import json
        balance_file = os.path.join(os.path.dirname(__file__), "..", "data", "balance.json")
        try:
            os.makedirs(os.path.dirname(balance_file), exist_ok=True)
            if not os.path.exists(balance_file):
                with open(balance_file, "w") as f:
                    json.dump({"equity": 0, "last_update": ""}, f)
                logger.info("已建立餘額暫存檔，初始值 0")
        except Exception as e:
            logger.warning(f"初始化餘額暫存檔失敗: {e}")

    def _get_balance(self) -> float:
        """讀取暫存餘額"""
        import json
        balance_file = os.path.join(os.path.dirname(__file__), "..", "data", "balance.json")
        try:
            with open(balance_file, "r") as f:
                return json.load(f).get("equity", 0)
        except:
            return 0

    def _update_balance(self, pnl: float):
        """將淨損益累加入暫存餘額"""
        import json
        balance_file = os.path.join(os.path.dirname(__file__), "..", "data", "balance.json")
        current = self._get_balance()
        new_balance = current + pnl
        with open(balance_file, "w") as f:
            json.dump({"equity": new_balance, "last_update": datetime.datetime.now().isoformat()}, f)
        logger.info(f"餘額更新: {current:+,.0f} -> {new_balance:+,.0f} NTD (本次 {pnl:+,.0f})")

    def _send_close_order(self, lots: int, stage_type: str, reason: str):
        pos = self.active_position
        if not pos: return
        
        pos['pending_close'] = {
            'req_lots': lots,
            'filled_lots': 0,
            'total_value': 0.0,
            'stage_type': stage_type,
            'reason': reason
        }
        
        if self.api is not None and self.contract is not None:
            try:
                # 平倉單：多單賣出，空單買進
                act = sj.Action.Sell if pos['direction'] == "LONG" else sj.Action.Buy
                order = self.api.Order(
                    action=act,
                    price=0,
                    quantity=lots,
                    order_type=sj.OrderType.ROD,  # Shioaji 市價有時也可使用 ROD
                    price_type=sj.FuturesPriceType.MKT if hasattr(sj, 'FuturesPriceType') else sj.StockPriceType.MKT
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="平倉單")
                logger.signal(f"✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: {reason})")
            except Exception as e:
                # [CRITICAL FIX] 下單失敗時，必須立即釋放 pending_close 標記！
                # 否則持倉將永久卡在 pending_close 狀態，後續所有訊號與止損檢查全部被鎖死！
                pos.pop('pending_close', None)
                logger.error(f"❌ [Shioaji 平倉單下單失敗]: {str(e)}")
                try:
                    fail_msg = (
                        f"🚨 <b>[Shioaji 平倉委託失敗警報]</b>\n"
                        f"━━━━━━━━━━━━━━━━━━\n"
                        f"<b>原因</b>：{reason}\n"
                        f"<b>口數</b>：{lots} 口\n"
                        f"<b>錯誤訊息</b>：<code>{str(e)}</code>\n"
                        f"⚠️ 已自動解除 pending 鎖定，系統後續將繼續監控並嘗試平倉。"
                    )
                    send_telegram_notification(fail_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
                except Exception:
                    pass
        else:
            # 模擬模式 (無真實 API)：直接模擬成交回報
            sim_price = pos['entry_price']
            
            if stage_type in ['SL', 'SL1'] or 'SL' in reason:
                # 停損觸發：優先找 sl2，若無則用 sl
                sim_price = pos.get('sl2', pos.get('sl', pos['entry_price'])) if 'SL2' in reason else pos.get('sl', pos['entry_price'])
            elif stage_type == 'TP1' or 'TP1' in reason:
                # 二階停利第一階段
                sim_price = pos.get('tp1', pos['entry_price'])
            elif '單一停利' in reason or '目標' in reason or 'TP' in reason:
                # 單一停利或最終目標
                sim_price = pos.get('tp2', pos.get('tp1', pos['entry_price']))
            else:
                # 反向訊號提早平倉、強制平倉等，用當前 K 線收盤價或現價
                if self.current_bar_1m is not None:
                    sim_price = self.current_bar_1m['close']
                    
            # 容錯處理：如果有設定但卻是 NaN，則抓市價
            if pd.isna(sim_price) and self.current_bar_1m is not None:
                sim_price = self.current_bar_1m['close']
            
            # 使用當前時間模擬成交，或者因為沒有最新 K 線價格，簡單傳入 0 讓 _process_settlement_deal 使用上次理論價格...
            # 其實最好的方法是直接傳遞一個假的 msg 到 _on_order_callback
            msg = {
                'action': 'Sell' if pos['direction'] == 'LONG' else 'Buy',
                'price': sim_price,
                'quantity': lots
            }
            deal_state = getattr(getattr(sc, 'OrderState', None), 'FuturesDeal', getattr(getattr(sj, 'OrderState', None), 'FuturesDeal', 10))
            self._on_order_callback(deal_state, msg)

    def _check_position_settlement(self, last_bar: Dict[str, Any]):
        """即時檢查持倉是否到達 TP1 (3.0x RR)、保本點 SL、或反轉訊號，並自動送出平倉委託"""
        pos = self.active_position
        if pos is None:
            return

        if 'pending_close' in pos:
            return

        if self.isq_mode:
            bar_time = last_bar['ts'].time()
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second
            if self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                close_lots = pos.get('remaining_lots', pos.get('lots', 0))
                if close_lots > 0:
                    self._send_close_order(
                        close_lots,
                        'FINAL',
                        f"⏰ 當沖強制平倉 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})"
                    )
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

