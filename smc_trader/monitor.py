import datetime
import glob
import json
import math
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shioaji as sj
import shioaji.constant as sc

# 相容 Shioaji SDK 新舊版命名空間：若頂層 shioaji 未匯出常數則自 shioaji.constant 補齊
for _const_name in ("Action", "OrderType", "FuturesPriceType", "StockPriceType", "QuoteType", "OrderState"):
    if not hasattr(sj, _const_name) and hasattr(sc, _const_name):
        setattr(sj, _const_name, getattr(sc, _const_name))

import smc_trader.config as _cfg
from smc_trader.config import (
    ATR_MULT,
    COMMISSION_FEE,
    DEFAULT_ADD_ON_MODE,
    DEFAULT_ENTRY_MODE,
    DEFAULT_ISQ_MODE,
    DEFAULT_RR,
    DEFAULT_SL_MODE,
    DEFAULT_TIME_FILTER,
    DEFAULT_TP_MODE,
    ENTRY_WINDOW_END,
    ENTRY_WINDOW_START,
    INTRADAY_EXIT_END,
    INTRADAY_EXIT_START,
    MAX_GAP_FILTER_POINTS,
    MAX_PENDING_BARS,
    MAX_POSITION_LOTS,
    MAX_SL_POINTS,
    MIN_SIGNAL_LEVEL,
    MIN_SL_POINTS,
    SHIOAJI_API_KEY,
    SHIOAJI_SECRET_KEY,
    SHIOAJI_SIMULATION,
    SLIPPAGE_POINTS,
    SWING_WINDOW_1M,
    SWING_WINDOW_5M,
    TELEGRAM_SETTLEMENT_CHAT_ID,
    TELEGRAM_SIGNAL_CHAT_ID,
    TP1_RR,
    VOLUME_MA_PERIOD,
    VOLUME_MULT,
)
from smc_trader.logger import get_logger
from smc_trader.smc_detector import SMCDetector
from smc_trader.telegram_sender import flush_telegram_queue, send_telegram_notification

try:
    from smc_trader.data_provider import normalize_1m_timestamps, resolve_shioaji_contract
except ImportError:
    normalize_1m_timestamps = None
    resolve_shioaji_contract = None

# ANSI 顏色設定
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_BLUE = "\033[94m"
C_CYAN = "\033[96m"
C_BOLD = "\033[1m"
C_RESET = "\033[0m"

# 滾動快取最大保留 K 線數（需足夠涵蓋 5M 結構暖機與歷史對齊）
MAX_HISTORY_BARS = 3000

# 單邊滑價與手續費之來回常數（動態點值與稅率於計算時自 config 讀取）
ROUNDTRIP_SLIPPAGE_PTS = SLIPPAGE_POINTS * 2

logger = get_logger()


def _fallback_normalize_1m_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """備援時間戳正規化：若尚無 data_provider.normalize_1m_timestamps，將整盤收盤 bar-END 轉 bar-START。"""
    if df is None or df.empty or "ts" not in df.columns:
        return df
    out = df.copy()
    ts = pd.to_datetime(out["ts"])
    has_bar_end = ((ts.dt.hour == 13) & (ts.dt.minute == 45)).any() or (
        (ts.dt.hour == 5) & (ts.dt.minute == 0)
    ).any()
    if has_bar_end:
        ts = ts - pd.Timedelta(minutes=1)
    out["ts"] = ts.dt.floor("min")
    return out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)


def _fallback_resolve_mini_contract(api: Any, symbol: str = "MXFR1") -> Any:
    """備援小/微台合約解析：嚴禁退回大台 TXF/TXFR1。"""
    if api is None or not hasattr(api, "Contracts"):
        return None
    futures = getattr(api.Contracts, "Futures", None)
    if futures is None:
        return None

    requested = (symbol or "MXFR1").upper()
    if requested.startswith("TXF"):
        raise ValueError(f"拒絕解析大台合約 {symbol}，僅允許微台/小台 (MXF/MTX)")

    group_candidates = ["MXF", "MTX"]
    code_candidates = [requested] if requested.startswith(("MXF", "MTX")) else []
    for code in ("MXFR1", "MTXR1"):
        if code not in code_candidates:
            code_candidates.append(code)

    if hasattr(futures, "get"):
        for gk in group_candidates:
            try:
                grp = futures.get(gk)
                if grp is None:
                    continue
                for code in code_candidates:
                    c = grp.get(code) if hasattr(grp, "get") else None
                    if c is not None:
                        return c
                    try:
                        c = grp[code]
                        if c is not None:
                            return c
                    except (KeyError, TypeError, IndexError):
                        pass
                # 退回最近交割 MXF* 合約
                if gk == "MXF" and hasattr(grp, "values"):
                    mxf_contracts = [
                        c for c in grp.values()
                        if getattr(c, "code", "").startswith("MXF")
                    ]
                    if mxf_contracts:
                        mxf_contracts.sort(key=lambda c: getattr(c, "delivery_date", getattr(c, "code", "")))
                        return mxf_contracts[0]
            except Exception:
                pass
        for code in code_candidates:
            try:
                c = futures.get(code)
                if c is not None and not str(getattr(c, "code", "")).startswith("TXF"):
                    return c
            except Exception:
                pass

    for gk in group_candidates:
        try:
            grp = getattr(futures, gk, None)
            if grp is None:
                continue
            for code in code_candidates:
                try:
                    c = grp[code]
                    if c is not None:
                        return c
                except (KeyError, TypeError, IndexError):
                    pass
                c = getattr(grp, code, None)
                if c is not None:
                    return c
        except Exception:
            pass

    return None


class LiveMonitor:
    """
    SMC+SNR 台指期即時監控器。
    動態接收 (或模擬) 報價，合建成 1M 與 5M K 線，並即時識別 SMC 指標與信號。
    """

    def __init__(
        self,
        mode: str = "mock",
        api_key: str = "",
        secret_key: str = "",
        time_filter: bool = DEFAULT_TIME_FILTER,
        entry_mode: str = DEFAULT_ENTRY_MODE,
        sl_mode: str = DEFAULT_SL_MODE,
        tp_mode: str = DEFAULT_TP_MODE,
        isq_mode: bool = DEFAULT_ISQ_MODE,
        add_on_mode: bool = DEFAULT_ADD_ON_MODE,
        tp1_rr: Optional[float] = None,
        default_rr: Optional[float] = None,
        max_pending_bars: Optional[int] = None,
        min_sl_points: Optional[float] = None,
        max_sl_points: Optional[float] = None,
        max_position_lots: Optional[int] = None,
        min_signal_level: Optional[int] = None,
        balance_file: Optional[str] = None,
        rolling_cache_file: Optional[str] = None,
        tick_exit_enabled: bool = True,
    ):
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
        self.tick_exit_enabled = bool(tick_exit_enabled)
        self.tp1_rr = float(tp1_rr if tp1_rr is not None else TP1_RR)
        self.default_rr = float(default_rr if default_rr is not None else DEFAULT_RR)
        self.max_pending_bars = int(
            max_pending_bars if max_pending_bars is not None else MAX_PENDING_BARS
        )
        self.min_sl_points = float(
            min_sl_points if min_sl_points is not None else MIN_SL_POINTS
        )
        self.max_sl_points = float(
            max_sl_points if max_sl_points is not None else MAX_SL_POINTS
        )
        self.max_position_lots = int(
            max_position_lots if max_position_lots is not None else MAX_POSITION_LOTS
        )
        self.min_signal_level = int(
            min_signal_level if min_signal_level is not None else MIN_SIGNAL_LEVEL
        )
        if self.min_signal_level < 1:
            raise ValueError(f"min_signal_level must be >= 1, got {self.min_signal_level}")

        self.mode = mode
        self.api_key = api_key
        self.secret_key = secret_key
        self.contract_code = getattr(_cfg, "CONTRACT_CODE", "MXFR1")
        if str(self.contract_code).upper().startswith("TXF"):
            self.contract_code = "MXFR1"

        self.detector = SMCDetector(
            swing_window_5m=SWING_WINDOW_5M,
            swing_window_1m=SWING_WINDOW_1M,
            volume_ma_period=VOLUME_MA_PERIOD,
            volume_mult=VOLUME_MULT,
            atr_mult=ATR_MULT,
            pullback_buffer_pts=20.0,
        )

        # 全域可重入鎖：保護 active_position、pending_entry_order、history_1m、current_bar_1m 與連線狀態
        self._lock = threading.RLock()

        # 歷史 1M K 線數據庫與進行中 K 線
        self.history_1m: List[Dict[str, Any]] = []
        self.current_bar_1m: Optional[Dict[str, Any]] = None

        # 持倉與掛單狀態追蹤
        self.active_position: Optional[Dict[str, Any]] = None
        self.pending_entry_order: Optional[Dict[str, Any]] = None
        self.mock_pending_order: Optional[Dict[str, Any]] = None

        # 最近一次收到 tick 的時間
        self.last_tick_time: Optional[datetime.datetime] = None

        # Shioaji API / 合約物件
        self.api: Optional[Any] = None
        self.contract: Optional[Any] = None

        # 帳戶模式隔離餘額檔（絕不覆蓋歷史 data/balance.json）
        if balance_file is not None:
            self.balance_file = balance_file
        else:
            mode_tag = "shioaji" if self.mode == "shioaji" else "mock"
            self.balance_file = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "data", f"balance_{mode_tag}.json")
            )
        self.rolling_cache_file = rolling_cache_file

        self._init_balance_file()
        if self.mode != "shioaji":
            self._init_history()

    @staticmethod
    def _normalize_action(action: Any) -> Optional[str]:
        """將 Shioaji Action enum 或字串正規化為 'Buy' / 'Sell'。"""
        if action is None:
            return None
        val = getattr(action, "value", None)
        s = str(val if val is not None else action).strip()
        if "." in s:
            s = s.split(".")[-1]
        low = s.lower()
        if low in ("buy", "b"):
            return "Buy"
        if low in ("sell", "s"):
            return "Sell"
        return None

    @staticmethod
    def _extract_order_id(msg: Dict[str, Any]) -> Optional[str]:
        """從 Shioaji callback payload 擷取委託序號或單號。"""
        if not isinstance(msg, dict):
            return None
        order_part = msg.get("order") if isinstance(msg.get("order"), dict) else {}
        status_part = msg.get("status") if isinstance(msg.get("status"), dict) else {}
        for cand in (
            order_part.get("id"),
            order_part.get("ordno"),
            status_part.get("id"),
            msg.get("id"),
            msg.get("ordno"),
        ):
            if cand is not None and str(cand).strip() != "":
                return str(cand)
        return None

    @staticmethod
    def _extract_trade_id(trade: Any) -> Optional[str]:
        """從 Shioaji Trade 物件擷取可與 callback 比對的識別碼。"""
        if trade is None:
            return None
        order = getattr(trade, "order", None)
        status = getattr(trade, "status", None)
        for cand in (
            getattr(order, "id", None),
            getattr(order, "ordno", None),
            getattr(status, "id", None),
        ):
            if cand is not None and str(cand).strip() != "":
                return str(cand)
        return None

    @staticmethod
    def _is_order_rejected_or_cancelled(msg: Dict[str, Any]) -> Tuple[bool, str]:
        """判斷 FuturesOrder 回報是否代表拒單、失敗或已取消。"""
        if not isinstance(msg, dict):
            return False, ""
        st = msg.get("status")
        st_name = ""
        if isinstance(st, dict):
            st_name = str(st.get("status") or st.get("state") or "")
        elif st is not None:
            st_name = str(getattr(st, "name", st))

        op = msg.get("operation") if isinstance(msg.get("operation"), dict) else {}
        op_code = str(op.get("op_code", "")).strip()
        op_type = str(op.get("op_type", "")).strip()
        op_msg = str(op.get("op_msg", "")).strip()

        norm = st_name.strip().lower()
        if "." in norm:
            norm = norm.split(".")[-1]
        if norm in ("cancelled", "canceled", "failed", "inactive", "rejected", "error"):
            return True, op_msg or st_name
        if op_code and op_code != "00":
            return True, op_msg or f"op_code={op_code}"
        if op_type.lower() in ("failed", "reject", "rejected"):
            return True, op_msg or op_type
        return False, ""

    def _normalize_df_1m(self, df: pd.DataFrame) -> pd.DataFrame:
        """統一透過 data_provider.normalize_1m_timestamps 正規化 1M 時間戳（必要時走備援）。"""
        if normalize_1m_timestamps is not None:
            return normalize_1m_timestamps(df)
        return _fallback_normalize_1m_timestamps(df)

    def _resolve_contract(self, api: Any, symbol: Optional[str] = None) -> Any:
        """安全取得微台/小台期貨合約物件，絕不退回大台 TXF/TXFR1。"""
        target = symbol or self.contract_code or getattr(_cfg, "CONTRACT_CODE", "MXFR1")
        if str(target).upper().startswith("TXF"):
            raise ValueError(f"禁止解析大台合約 {target}，僅允許微台/小台合約")

        if resolve_shioaji_contract is not None:
            contract = resolve_shioaji_contract(api, target)
        else:
            contract = _fallback_resolve_mini_contract(api, target)

        if contract is not None:
            code = str(getattr(contract, "code", "")).upper()
            if code.startswith("TXF"):
                raise ValueError(f"合約解析違規回傳大台 {code}，已拒絕下單")
        return contract

    def _get_rolling_cache_path(self) -> str:
        if self.rolling_cache_file is not None:
            return self.rolling_cache_file
        from smc_trader.config import DATA_CACHE_DIR
        return os.path.join(DATA_CACHE_DIR, f"shioaji_{self.contract_code}_latest.csv")

    def _init_history(self):
        """加載初始歷史數據（shioaji 優先使用專用滾動快取，絕不修改 TXFR1 歷史檔）。"""
        logger.info("正在載入初始歷史數據，建立結構基礎...")
        from smc_trader.config import DATA_CACHE_DIR

        rolling_cache = self._get_rolling_cache_path()
        legacy_latest = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_latest.csv")

        latest_cache = None
        if self.mode == "shioaji":
            if os.path.exists(rolling_cache):
                latest_cache = rolling_cache
            elif os.path.exists(legacy_latest):
                latest_cache = legacy_latest
            else:
                cache_files = glob.glob(os.path.join(DATA_CACHE_DIR, f"shioaji_{self.contract_code}_*.csv"))
                if not cache_files:
                    cache_files = glob.glob(os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_*.csv"))
                latest_cache = max(cache_files, key=os.path.getmtime) if cache_files else None
        else:
            if os.path.exists(rolling_cache):
                latest_cache = rolling_cache
            elif os.path.exists(legacy_latest):
                latest_cache = legacy_latest

        if latest_cache:
            try:
                df_cache = pd.read_csv(latest_cache)
                df_cache = self._normalize_df_1m(df_cache)
                df_init = df_cache.tail(MAX_HISTORY_BARS).copy()
                with self._lock:
                    self.history_1m = [
                        {
                            "ts": pd.to_datetime(r["ts"]).to_pydatetime().replace(tzinfo=None),
                            "open": float(r["open"]),
                            "high": float(r["high"]),
                            "low": float(r["low"]),
                            "close": float(r["close"]),
                            "volume": int(r["volume"]),
                        }
                        for _, r in df_init.iterrows()
                    ]
                logger.info(
                    f"成功自本地快取檔案 {os.path.basename(latest_cache)} 載入 {len(self.history_1m)} 根真實 1M K 線歷史數據！"
                )

                if self.api is not None:
                    self._backfill_history_gap()
                else:
                    last_ts = self.history_1m[-1]["ts"] if self.history_1m else None
                    if last_ts is not None:
                        gap = datetime.datetime.now() - last_ts
                        if gap > datetime.timedelta(hours=1):
                            logger.warning(
                                f"⚠️ 快取最後一筆資料時間為 {last_ts}（距今 {gap}），"
                                f"但目前沒有已登入的 Shioaji API 可以補拉缺口。"
                            )
                return
            except Exception as e:
                logger.warning(f"嘗試自本地快取加載數據時失敗: {str(e)}，將改採隨機數據生成...")

        # Fallback 或 mock 模式
        np.random.seed(42)
        base_price = 20000.0
        now = datetime.datetime.now().replace(second=0, microsecond=0)
        bars: List[Dict[str, Any]] = []
        for i in range(400):
            ts = now - datetime.timedelta(minutes=400 - i)
            o = base_price + np.random.normal(0, 5.0)
            c = o + np.random.normal(0, 5.0)
            h = max(o, c) + max(0, np.random.exponential(2.0))
            l = min(o, c) - max(0, np.random.exponential(2.0))
            vol = np.random.randint(200, 1000)
            if i % 80 == 40:
                l -= 30.0
            if i % 80 == 70:
                h += 30.0
            bars.append({
                "ts": ts,
                "open": round(o, 1),
                "high": round(h, 1),
                "low": round(l, 1),
                "close": round(c, 1),
                "volume": int(vol),
            })
            base_price = c
        with self._lock:
            self.history_1m = bars
        logger.info(f"初始模擬歷史數據載入完畢，共 {len(self.history_1m)} 根 K 線。")

    def _merge_bars_into_history(self, new_bars: List[Dict[str, Any]]) -> int:
        """將新 K 棒合併進 history_1m，去重、依時間排序並保留最多 MAX_HISTORY_BARS 根。"""
        with self._lock:
            by_ts: Dict[datetime.datetime, Dict[str, Any]] = {}
            for bar in self.history_1m:
                ts = pd.to_datetime(bar["ts"]).to_pydatetime().replace(tzinfo=None)
                by_ts[ts] = {**bar, "ts": ts}
            added = 0
            for bar in new_bars:
                ts = pd.to_datetime(bar["ts"]).to_pydatetime().replace(tzinfo=None)
                if ts not in by_ts:
                    added += 1
                by_ts[ts] = {**bar, "ts": ts}
            sorted_ts = sorted(by_ts.keys())
            if len(sorted_ts) > MAX_HISTORY_BARS:
                sorted_ts = sorted_ts[-MAX_HISTORY_BARS:]
            self.history_1m = [by_ts[ts] for ts in sorted_ts]
            return added

    def _backfill_history_gap(self, max_backfill_days: int = 5):
        """用已登入的 self.api 補拉缺口，將 kbars 時間減 1 分鐘轉 bar-START 並去重排序。"""
        with self._lock:
            if not self.history_1m:
                return
            last_ts = self.history_1m[-1]["ts"]
        now = datetime.datetime.now()
        gap = now - last_ts
        if gap <= datetime.timedelta(minutes=2):
            logger.info("快取資料已經夠新，不需要補拉缺口。")
            return

        fetch_start = last_ts + datetime.timedelta(minutes=1)
        max_start = now - datetime.timedelta(days=max_backfill_days)
        if fetch_start < max_start:
            logger.warning(
                f"⚠️ 快取缺口長達 {gap}，超過安全上限 {max_backfill_days} 天，只回補最近 {max_backfill_days} 天。"
            )
            fetch_start = max_start

        try:
            contract = self._resolve_contract(self.api, self.contract_code)
            if contract is None:
                logger.warning(f"補拉缺口時找不到 {self.contract_code} 合約，略過，沿用現有快取。")
                return

            start_str = fetch_start.strftime("%Y-%m-%d")
            end_str = now.strftime("%Y-%m-%d")
            logger.info(f"🔄 偵測到快取缺口（最後資料：{last_ts}），正在用 Shioaji API 補拉 {start_str} ~ {end_str} 的 1M K 線...")

            kbars = self.api.kbars(contract=contract, start=start_str, end=end_str)
            if not kbars or len(kbars.ts) == 0:
                logger.warning("補拉區間內 Shioaji 未回傳任何資料（可能為非交易時段），沿用現有快取。")
                return

            df_new = pd.DataFrame({**kbars})
            # Shioaji api.kbars 為 bar-END 時間戳，減 1 分鐘轉為 bar-START
            df_new["ts"] = (pd.to_datetime(df_new["ts"]) - pd.Timedelta(minutes=1)).dt.floor("min")
            df_new = df_new.rename(columns={
                "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
            })
            df_new = df_new[["ts", "open", "high", "low", "close", "volume"]]
            df_new = df_new[df_new["ts"] > last_ts].drop_duplicates(subset=["ts"]).sort_values("ts")

            if df_new.empty:
                logger.info("補拉結果跟既有快取重疊，沒有新資料需要接上。")
                return

            new_bars = [
                {
                    "ts": pd.to_datetime(r["ts"]).to_pydatetime().replace(tzinfo=None),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": int(r["volume"]),
                }
                for _, r in df_new.iterrows()
            ]
            added = self._merge_bars_into_history(new_bars)
            logger.info(
                f"✅ 補拉完成，接上 {added} 根新K線，history_1m 目前共 {len(self.history_1m)} 根"
                f"（最新：{self.history_1m[-1]['ts']}）。"
            )
            self._save_rolling_cache()
        except Exception as e:
            logger.warning(f"補拉快取缺口時發生例外：{str(e)}，沿用現有快取繼續運行。")

    def _save_rolling_cache(self):
        """僅在 shioaji 模式下將 history_1m 寫回專用 MXFR1/MTXR1 滾動快取，絕不污染 TXFR1 歷史檔。"""
        if self.mode != "shioaji":
            return
        with self._lock:
            if not self.history_1m:
                return
            snapshot = list(self.history_1m)
        try:
            cache_file = self._get_rolling_cache_path()
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            df = pd.DataFrame(snapshot)
            df.to_csv(cache_file, index=False)
            logger.info(f"💾 已將最新歷史資料（共 {len(snapshot)} 根）寫回滾動快取：{cache_file}")
        except Exception as e:
            logger.warning(f"寫回滾動快取失敗：{str(e)}")

    def _is_txf_trading_time(self, dt: Optional[datetime.datetime] = None) -> bool:
        """判斷目前時間是否為台指期撮合交易時段。"""
        if dt is None:
            dt = datetime.datetime.now()
        weekday = dt.weekday()
        hm = (dt.hour, dt.minute)
        if weekday == 6:
            return False
        if weekday == 5:
            return hm < (5, 0)
        if weekday == 0:
            return ((8, 45) <= hm < (13, 45)) or (hm >= (15, 0))
        return (hm < (5, 0)) or ((8, 45) <= hm < (13, 45)) or (hm >= (15, 0))

    @staticmethod
    def _is_off_hours(dt: datetime.datetime) -> bool:
        t = dt.time()
        return (datetime.time(13, 45) <= t < datetime.time(15, 0)) or (
            datetime.time(5, 0) <= t < datetime.time(8, 45)
        )

    def _safe_logout(self):
        """安全登出 Shioaji API，忽略 Session 已中斷或不存在的錯誤。"""
        with self._lock:
            api = self.api
        if api is not None:
            try:
                api.logout()
            except Exception:
                pass

    def _reconcile_broker_positions(self) -> None:
        """開機與斷線重連時向 Shioaji 查詢真實未平倉部位並與本地狀態對帳。"""
        with self._lock:
            api = self.api
            contract = self.contract
            if api is None or not hasattr(api, "list_positions"):
                return

            account = getattr(api, "futopt_account", None)
            if hasattr(api, "update_status"):
                try:
                    api.update_status(account)
                except Exception as e:
                    logger.warning(f"對帳前 update_status 略過: {e}")

            try:
                positions = api.list_positions(account) if account is not None else api.list_positions()
            except Exception as e:
                logger.warning(f"查詢 Shioaji 真實部位失敗，略過對帳: {e}")
                return

            target_prefixes = ("MXF", "MTX")
            if contract is not None:
                c_code = str(getattr(contract, "code", "")).upper()
                if c_code[:3] in ("MXF", "MTX"):
                    target_prefixes = (c_code[:3], "MXF", "MTX")

            long_qty = 0
            long_val = 0.0
            short_qty = 0
            short_val = 0.0
            for p in positions or []:
                p_code = str(getattr(p, "code", "")).upper()
                if p_code and not p_code.startswith(target_prefixes):
                    continue
                qty = int(getattr(p, "quantity", 0) or 0)
                if qty <= 0:
                    continue
                price = float(getattr(p, "price", 0.0) or 0.0)
                act = self._normalize_action(getattr(p, "direction", None))
                if act == "Buy":
                    long_qty += qty
                    long_val += price * qty
                elif act == "Sell":
                    short_qty += qty
                    short_val += price * qty

            net_qty = long_qty - short_qty
            broker_dir: Optional[str] = None
            broker_lots = 0
            broker_avg = 0.0
            if net_qty > 0:
                broker_dir = "LONG"
                broker_lots = net_qty
                broker_avg = (long_val / long_qty) if long_qty > 0 else 0.0
            elif net_qty < 0:
                broker_dir = "SHORT"
                broker_lots = abs(net_qty)
                broker_avg = (short_val / short_qty) if short_qty > 0 else 0.0

            if broker_lots > 0 and self.active_position is None:
                # 券商有真實未平倉部位但本地空手：重建 active_position 接管風控
                sl_dist = self.max_sl_points
                if broker_dir == "LONG":
                    sl_price = broker_avg - sl_dist
                    tp1_price = broker_avg + sl_dist * self.tp1_rr
                    tp2_price = broker_avg + sl_dist * self.default_rr
                else:
                    sl_price = broker_avg + sl_dist
                    tp1_price = broker_avg - sl_dist * self.tp1_rr
                    tp2_price = broker_avg - sl_dist * self.default_rr

                self.active_position = {
                    "direction": broker_dir,
                    "entry_price": broker_avg,
                    "real_entry_price": broker_avg,
                    "entry_filled_lots": broker_lots,
                    "entry_fill_value": broker_avg * broker_lots,
                    "entry_notice_sent": True,
                    "sl": sl_price,
                    "sl2": sl_price,
                    "sl1_hit": False,
                    "tp1": tp1_price,
                    "tp2": tp2_price,
                    "stage": 1,
                    "signal_level": 1,
                    "lots": broker_lots,
                    "addon_count": 0,
                    "reconciled": True,
                }
                self.pending_entry_order = None
                self.mock_pending_order = None
                tp_label = "TP" if self.tp_mode == "single" else "TP1"
                tp_disp = tp2_price if self.tp_mode == "single" else tp1_price
                warn_msg = (
                    f"🔄 [部位對帳恢復] 偵測到券商尚有 {broker_dir} {broker_lots} 口 @ {broker_avg:.1f}，"
                    f"已重建監控接管風控 (SL={sl_price:.1f}, {tp_label}={tp_disp:.1f})。"
                )
                logger.warning(warn_msg)
                send_telegram_notification(warn_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
            elif broker_lots == 0 and self.active_position is not None:
                # 券商已無部位但本地仍有殘留或 pending_close：清除本地部位
                logger.warning("⚠️ [部位對帳清理] 券商帳戶已無未平倉部位，清除本地殘留 active_position / pending_close。")
                self.active_position = None
            elif broker_lots > 0 and self.active_position is not None:
                pos = self.active_position
                # 重連時舊 session 的 pending_close 回報無法送達，先解除過期鎖並校正口數
                if "pending_close" in pos:
                    logger.warning("⚠️ [部位對帳解鎖] 重連後清除未結算之 pending_close，並依券商口數校正。")
                    pos.pop("pending_close", None)
                pos["direction"] = broker_dir
                pos["lots"] = broker_lots
                pos["entry_filled_lots"] = broker_lots
                if broker_avg > 0:
                    pos["entry_fill_value"] = broker_avg * broker_lots
                    pos["real_entry_price"] = broker_avg
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = broker_lots

    def _setup_shioaji_connection(self, is_reconnect: bool = False):
        """初始化或重新建立 Shioaji 連線、登入、對帳與行情訂閱。"""
        if not self.api_key or not self.secret_key:
            raise ValueError("Shioaji 登入資訊不足，請設定 api_key 與 secret_key")

        with self._lock:
            if is_reconnect:
                logger.info(f"{C_CYAN}正在自動重新連線 Shioaji API...{C_RESET}")
                self._safe_logout()
                # 重連前清除斷線前尚未收線的殘留 K 棒，避免與回補整分 kbars 重複或倒序
                self.current_bar_1m = None
            else:
                logger.info(f"{C_CYAN}正在登入 Shioaji API 進行實時監控...{C_RESET}")

            api = sj.Shioaji(simulation=SHIOAJI_SIMULATION)
            api.login(api_key=self.api_key, secret_key=self.secret_key, receive_window=60000)
            logger.info(f"{C_GREEN}登入成功！正在取得微台/小台近月合約 ({self.contract_code})...{C_RESET}")

            api.set_order_callback(self._on_order_callback)

            contract = self._resolve_contract(api, self.contract_code)
            if contract is None:
                raise ValueError(f"找不到 {self.contract_code} 期貨合約")

            self.api = api
            self.contract = contract

            @api.on_tick_fop_v1()
            def on_tick(exchange, tick):
                try:
                    # 過濾盤前/收盤試撮 Tick
                    if getattr(tick, "simtrade", 0):
                        return
                    price = float(tick.close)
                    vol = int(tick.volume)
                    dt = tick.datetime
                    self._process_new_tick(price, vol, dt)
                except Exception as e:
                    logger.exception(f"處理即時 Tick 時發生例外，本筆 tick 已略過: {e}")

            api.quote.subscribe(contract, quote_type=sj.QuoteType.Tick)
            self.last_tick_time = datetime.datetime.now()

            if not is_reconnect:
                self._init_history()
                self._reconcile_broker_positions()
                logger.info(f"{C_GREEN}訂閱商品: {contract.code} - {contract.name}{C_RESET}")
                logger.info(f"{C_YELLOW}開始接收即時報價，按下 Ctrl+C 結束監控。{C_RESET}")
                logger.info("=" * 60)
                logger.info(f"{C_GREEN}訂閱成功！正在進行初始 SMC 結構運算...{C_RESET}")
                try:
                    self._analyze_and_print_state(trigger_actions=False)
                except Exception as e:
                    logger.warning(f"初始 SMC 運算提醒: {str(e)}")
            else:
                logger.info("🔄 正在補拉斷線期間的歷史 K 線缺口...")
                try:
                    self._backfill_history_gap()
                except Exception as gap_err:
                    logger.warning(f"重連補拉缺口提醒: {gap_err}")
                self._reconcile_broker_positions()
                try:
                    self._analyze_and_print_state(trigger_actions=False)
                except Exception as e:
                    logger.warning(f"重連 SMC 運算提醒: {str(e)}")
                logger.info(f"{C_GREEN}✅ Shioaji 重連完成！已恢復即時報價監聽。{C_RESET}")

    def _place_shioaji_order_with_retry(self, order, purpose: str = "委託"):
        """僅對送出前認證錯誤（401/Token/Session）自動重登重試一次，避免斷線重試造成重複下單。"""
        with self._lock:
            if self.api is None or self.contract is None:
                raise RuntimeError("Shioaji API 或合約尚未初始化")

            max_attempts = 2
            for attempt in range(1, max_attempts + 1):
                try:
                    trade = self.api.place_order(self.contract, order)
                    return trade
                except Exception as e:
                    err_str = str(e)
                    is_auth_error = any(
                        kw in err_str
                        for kw in (
                            "401",
                            "Token is expired",
                            "Session error",
                            "SessionNotEstablished",
                            "NotReady",
                        )
                    )
                    if is_auth_error and attempt < max_attempts:
                        logger.warning(
                            f"⚠️ [Shioaji 下單攔截] {purpose} 送出時發生認證異常 ({err_str})，"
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
        """啟動監控（shioaji 模式失敗時直接報錯終止，嚴禁靜默切換至 mock）。"""
        try:
            if self.mode == "shioaji":
                try:
                    self._run_shioaji()
                except KeyboardInterrupt:
                    logger.info("監控已手動終止。")
                    return
                except Exception as e:
                    logger.error(f"❌ Shioaji 實盤監控異常終止（禁止退回 mock）: {str(e)}")
                    raise
            elif self.mode == "mock":
                try:
                    self._run_mock()
                except KeyboardInterrupt:
                    logger.info("模擬監控已手動終止。")
                    return
        finally:
            self._flush_current_bar_on_session_close(datetime.datetime.now(), allow_isq=False)
            self._save_rolling_cache()
            self._safe_logout()
            flush_telegram_queue(timeout=2.0)

    def _run_isq_cleanup(self, ref_dt: datetime.datetime) -> None:
        """於日盤收盤/當沖強平時段執行：撤銷未成交掛單並強平在途持倉，不觸發新開倉。"""
        with self._lock:
            if self.pending_entry_order is not None:
                self._cancel_pending_entry_order("⏰ 當沖強平時段撤銷未成交掛單")
            pos = self.active_position
            if pos is not None and "pending_close" not in pos:
                close_lots = pos.get("remaining_lots", pos.get("lots", 0))
                if close_lots > 0:
                    self._send_close_order(
                        close_lots,
                        "FINAL",
                        f"⏰ 當沖強制平倉 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})",
                    )

    def _flush_current_bar_on_session_close(
        self, now: Optional[datetime.datetime] = None, allow_isq: bool = True
    ) -> None:
        """進入休市（13:45 / 05:00）或結束時強制將進行中 K 棒歸檔入 history_1m，絕不觸發新開倉。"""
        if now is None:
            now = datetime.datetime.now()
        flushed = False
        with self._lock:
            if self.current_bar_1m is not None:
                bar = dict(self.current_bar_1m)
                self.current_bar_1m = None
                self._merge_bars_into_history([bar])
                flushed = True
                logger.info(f"📥 [休市強制收線] 已將未收盤 K 棒 ({bar['ts']}) 歸檔至 history_1m。")
            if allow_isq and self.isq_mode:
                t = now.time()
                if datetime.time(13, 45) <= t < datetime.time(15, 0):
                    self._run_isq_cleanup(now)
        if flushed:
            self._save_rolling_cache()

    def _run_shioaji(self):
        """使用 Shioaji API 真實訂閱台指期監控。"""
        self._setup_shioaji_connection(is_reconnect=False)

        RECONNECT_TIMEOUT_SECONDS = 90
        MARKET_CLOSED_LOG_INTERVAL = 300
        last_closed_notice_time = 0.0
        reconnect_cooldown_until = 0.0
        consecutive_reconnect_failures = 0
        was_trading = self._is_txf_trading_time(datetime.datetime.now())

        while True:
            time.sleep(1)
            now = datetime.datetime.now()
            is_trading = self._is_txf_trading_time(now)

            if was_trading and not is_trading:
                # 剛進入休市（13:45 或 05:00）：立即強制收線並執行 ISQ 清理
                self._flush_current_bar_on_session_close(now, allow_isq=True)
            was_trading = is_trading

            with self._lock:
                last_tick = self.last_tick_time
            idle = (now - last_tick).total_seconds() if last_tick is not None else 0.0

            if is_trading:
                if idle >= RECONNECT_TIMEOUT_SECONDS:
                    current_ts = time.time()
                    if current_ts >= reconnect_cooldown_until:
                        logger.warning(
                            f"⚠️ [連線中斷警報] 目前為台指期交易時段，但已 {int(idle)} 秒未收到即時報價！"
                            f"啟動自動重連、補拉缺口與部位對帳..."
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
                current_ts = time.time()
                if current_ts - last_closed_notice_time >= MARKET_CLOSED_LOG_INTERVAL:
                    logger.info("🌙 [非交易時段待機中] 台指期目前休市或盤後維護中，等待開盤...")
                    last_closed_notice_time = current_ts

    def _handle_order_status_event(self, msg: Dict[str, Any]) -> None:
        """處理 OrderState.FuturesOrder：於拒單/失敗/刪單時清除幽靈部位、回滾加碼或解鎖 pending_close。"""
        rejected, err_detail = self._is_order_rejected_or_cancelled(msg)
        if not rejected:
            return

        ord_id = self._extract_order_id(msg)
        ord_part = msg.get("order") if isinstance(msg.get("order"), dict) else {}
        action = self._normalize_action(ord_part.get("action") or msg.get("action"))

        # 1. 若為尚未開倉的限價掛單被取消/拒絕
        pending = self.pending_entry_order
        if pending is not None:
            pending_action = "Buy" if pending["direction"] == "LONG" else "Sell"
            pending_id = pending.get("ordno")
            if (ord_id and pending_id and ord_id == pending_id) or (action == pending_action and self.active_position is None):
                self.pending_entry_order = None
                self.mock_pending_order = None
                logger.warning(f"⚠️ [委託取消/拒單] 未成交限價進場單已解除 ({err_detail})")
                return

        pos = self.active_position
        if not pos:
            return

        entry_action = "Buy" if pos["direction"] == "LONG" else "Sell"
        close_action = "Sell" if pos["direction"] == "LONG" else "Buy"

        # 2.5 若為平倉前已主動撤銷之加碼單的延遲取消回報，優先依 ord_id 精確比對並忽略，避免誤觸 pending_close 的 action is None 備援或初倉拒單流程
        cancelled_addons = pos.get("_cancelled_addon_ordnos")
        if ord_id and isinstance(cancelled_addons, set) and ord_id in cancelled_addons:
            cancelled_addons.discard(ord_id)
            logger.info(f"ℹ️ [已撤加碼單回報確認] 委託 {ord_id} 已取消 ({err_detail})")
            return

        # 2. 若為平倉單拒單/取消：立即解除 pending_close（與對應 sl1_hit/pending_reverse_order）
        if "pending_close" in pos:
            close_info = pos["pending_close"]
            close_id = close_info.get("ordno")
            if (ord_id and close_id and ord_id == close_id) or (action == close_action) or (action is None):
                pos.pop("pending_close", None)
                if close_info.get("stage_type") == "SL1":
                    pos["sl1_hit"] = False
                if close_info.get("stage_type") == "REVERSE":
                    pos.pop("pending_reverse_order", None)
                logger.error(f"❌ [平倉委託拒單/取消] 已解除 pending_close 死鎖 ({err_detail})")
                send_telegram_notification(
                    f"🚨 <b>[平倉委託拒單/取消]</b> 已自動解除鎖定將重試\n原因：<code>{err_detail}</code>",
                    chat_id=TELEGRAM_SETTLEMENT_CHAT_ID,
                )
                return

        # 3. 若為加碼單拒單/取消：還原 _pre_addon_snapshot
        if pos.get("pending_addon") is not None:
            addon_info = pos["pending_addon"]
            addon_id = addon_info.get("ordno")
            if (ord_id and addon_id and ord_id == addon_id) or (action == entry_action) or (action is None):
                snap = pos.pop("_pre_addon_snapshot", None)
                pos.pop("pending_addon", None)
                if isinstance(snap, dict):
                    for k, v in snap.items():
                        if v is None and k == "remaining_lots":
                            pos.pop("remaining_lots", None)
                        else:
                            pos[k] = v
                logger.warning(f"⚠️ [加碼委託拒單/取消] 已回滾部位至加碼前狀態 ({err_detail})")
                return

        # 4. 初倉委託拒單/取消：0 成交則清除幽靈部位；部分成交則把口數對齊實得口數
        if action == entry_action or action is None:
            filled = int(pos.get("entry_filled_lots", 0) or 0)
            if filled <= 0:
                self.active_position = None
                logger.error(f"❌ [初倉委託拒單/取消] 0 口成交，已清除本地幽靈部位 ({err_detail})")
                send_telegram_notification(
                    f"🚨 <b>[初倉委託拒單/取消]</b> 已清除本地未成交部位\n原因：<code>{err_detail}</code>",
                    chat_id=TELEGRAM_SETTLEMENT_CHAT_ID,
                )
            elif filled < pos.get("lots", filled):
                pos["lots"] = filled
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = filled
                logger.warning(f"⚠️ [初倉部分成交後取消] 部位口數已鎖定為實得 {filled} 口 ({err_detail})")

    def _activate_pending_entry_on_deal(self, fill_price: float, fill_qty: int, ord_id: Optional[str]) -> bool:
        """當 pending_entry_order 收到進場 FuturesDeal 時轉為 active_position。"""
        pending = self.pending_entry_order
        if pending is None:
            return False

        self.pending_entry_order = None
        self.mock_pending_order = None

        target_lots = int(pending.get("lots", 2))
        pos = dict(pending)
        pos.pop("bars_pending", None)
        pos["target_lots"] = target_lots
        pos["lots"] = fill_qty
        pos["entry_filled_lots"] = fill_qty
        pos["entry_fill_value"] = fill_price * fill_qty
        pos["real_entry_price"] = fill_price
        if pending.get("trade") is not None:
            pos["entry_trade"] = pending["trade"]
        if ord_id:
            pos["entry_ordno"] = ord_id

        # 限價單成交後對齊 Backtester._make_position：更新實際成交價，維持原結構計算之 SL / SL2 / TP1 / TP2 不隨跳空平移
        if self.entry_mode == "limit":
            if not (self.sl_mode == "two_stage" and pending.get("sl2") is not None and not pd.isna(pending["sl2"])):
                pos["sl2"] = pos["sl"]
            pos["entry_price"] = fill_price

        self.active_position = pos
        return True

    def _on_order_callback(self, stat: Any, msg: dict):
        """處理 Shioaji 委託回報 (FuturesOrder) 與成交回報 (FuturesDeal)。"""
        try:
            with self._lock:
                os_cls = getattr(sj, "OrderState", None) or getattr(sc, "OrderState", None)
                futures_order = getattr(os_cls, "FuturesOrder", None)
                if stat == futures_order or getattr(stat, "name", "") == "FuturesOrder":
                    self._handle_order_status_event(msg)
                    return

                futures_deal = getattr(os_cls, "FuturesDeal", None)
                if stat == futures_deal or getattr(stat, "name", "") == "FuturesDeal":
                    action = self._normalize_action(msg.get("action"))
                    price = float(msg.get("price"))
                    fill_qty = int(msg.get("quantity"))
                    ord_id = self._extract_order_id(msg)
                    print()
                    logger.info(f"⚡ [成交回報] Action: {action or msg.get('action')}, 價格: {price}, 口數: {fill_qty}")

                    if fill_qty <= 0:
                        return

                    # 限價掛單首次成交
                    if self.active_position is None and self.pending_entry_order is not None:
                        pending_action = "Buy" if self.pending_entry_order["direction"] == "LONG" else "Sell"
                        if action is None or action == pending_action:
                            self._activate_pending_entry_on_deal(price, fill_qty, ord_id)
                            pos = self.active_position
                            self._send_open_report_if_needed(pos, price)
                            return

                    pos = self.active_position
                    if not pos:
                        logger.warning(f"⚠️ 收到無對應持倉之成交回報，已略過: Action={action}, 價格={price}, 口數={fill_qty}")
                        return

                    entry_action = "Buy" if pos["direction"] == "LONG" else "Sell"
                    close_action = "Sell" if pos["direction"] == "LONG" else "Buy"

                    # 嚴格依 action 區分開倉/加碼 vs 平倉成交；即使在 pending_close 期間遲到的進場成交也不得誤算為平倉
                    if action == entry_action or (action is None and "pending_close" not in pos):
                        pos["entry_filled_lots"] = pos.get("entry_filled_lots", 0) + fill_qty
                        pos["entry_fill_value"] = pos.get("entry_fill_value", 0.0) + price * fill_qty
                        pos["real_entry_price"] = pos["entry_fill_value"] / pos["entry_filled_lots"]

                        if pos.get("pending_addon") is not None:
                            addon_info = pos["pending_addon"]
                            addon_info["filled_lots"] = addon_info.get("filled_lots", 0) + fill_qty
                            prev_base = int(addon_info.get("base_lots", pos.get("remaining_lots", pos.get("lots", 0))))
                            pos["lots"] = prev_base + addon_info["filled_lots"]
                            if "remaining_lots" in pos:
                                pos["remaining_lots"] = pos["lots"]
                            if addon_info["filled_lots"] >= addon_info["req_lots"]:
                                pos["addon_count"] = pos.get("addon_count", 0) + 1
                                pos.pop("pending_addon", None)
                                pos.pop("_pre_addon_snapshot", None)
                                pos.pop("remaining_lots", None)
                        elif pos.get("target_lots") and pos["entry_filled_lots"] > pos.get("lots", 0):
                            pos["lots"] = min(pos["entry_filled_lots"], pos["target_lots"])

                        self._send_open_report_if_needed(pos, price)
                        return

                    if action == close_action or (action is None and "pending_close" in pos):
                        if "pending_close" not in pos:
                            logger.warning(
                                f"⚠️ 收到平倉方向成交但本地無 pending_close (Action={action}, qty={fill_qty}, price={price})，已略過。"
                            )
                            return
                        close_info = pos["pending_close"]
                        close_info["filled_lots"] = close_info.get("filled_lots", 0) + fill_qty
                        close_info["total_value"] = close_info.get("total_value", 0.0) + price * fill_qty

                        if close_info["filled_lots"] >= close_info["req_lots"]:
                            avg_exit = close_info["total_value"] / close_info["filled_lots"]
                            pos.pop("pending_close", None)
                            self._process_settlement_deal(avg_exit, close_info)
        except Exception as e:
            logger.error(f"處理成交/委託回報失敗: {e}")

    def _send_open_report_if_needed(self, pos: Dict[str, Any], fill_price: float) -> None:
        if pos.get("entry_notice_sent", False):
            return
        pos["entry_notice_sent"] = True
        direction = pos.get("direction", "UNKNOWN")
        dir_label = "多單買進" if direction == "LONG" else "空單賣出"
        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        e_int = int(round(float(fill_price)))
        sl_int = int(round(pos.get("sl", 0)))
        if self.tp_mode == "single":
            tp_int = int(round(pos.get("tp2", pos.get("tp1", 0))))
            tp_label = "目標 TP"
        else:
            tp_int = int(round(pos.get("tp1", 0)))
            tp_label = "目標 TP1"
        lots = pos.get("target_lots", pos.get("lots", 2))
        contract_label = getattr(self.contract, "code", None) or self.contract_code

        open_msg = (
            f"🆕 <b>[SMC 開倉戰報 - {contract_label}]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>成交時間</b>：{dt_str}\n"
            f"<b>交易方向</b>：{direction} ({dir_label})\n"
            f"<b>成交價格</b>：<code>{e_int}</code>\n"
            f"<b>設定 SL</b>：<code>{sl_int}</code>｜<b>{tp_label}</b>：<code>{tp_int}</code>\n"
            f"<b>委託口數</b>：{lots} 口"
        )
        send_telegram_notification(open_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def _latest_price(self) -> Optional[float]:
        with self._lock:
            if self.current_bar_1m is not None:
                return float(self.current_bar_1m["close"])
            if self.history_1m:
                return float(self.history_1m[-1]["close"])
            return None

    def _process_settlement_deal(self, exit_price: float, close_info: dict):
        """處理平倉完全成交後的損益計算與 Telegram 通知。"""
        pos = self.active_position
        if not pos:
            return

        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dir_label = "多單 (LONG)" if pos["direction"] == "LONG" else "空單 (SHORT)"
        entry_p = pos.get("real_entry_price", pos["entry_price"])
        req_lots = close_info["req_lots"]
        stage_type = close_info["stage_type"]
        reason = close_info["reason"]
        contract_label = getattr(self.contract, "code", None) or self.contract_code

        net_pts, net_pnl = self._calc_pnl(entry_p, exit_price, pos["direction"], req_lots)
        self._update_balance(net_pnl)
        balance_str = f"{self._get_balance():+,.0f} NTD"

        if stage_type in ("SL", "SL1"):
            stage_name = "停損出場" if stage_type == "SL" else "分批停損 (SL1)"
            msg = (
                f"🛑 <b>[SMC 平倉戰報 - {stage_name}]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期微/小台 ({contract_label})\n"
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

            if stage_type == "SL1":
                pos["pnl_stage1"] = pos.get("pnl_stage1", 0.0) + net_pnl
                self._remove_closed_entry_basis(pos, entry_p, req_lots)
                if self.mode == "shioaji":
                    remaining = int(pos.get("entry_filled_lots", 0) or 0)
                else:
                    remaining = max(0, int(pos.get("remaining_lots", pos.get("lots", 2))) - req_lots)
                pos["remaining_lots"] = remaining
                if remaining <= 0:
                    if "pending_new_order" in pos:
                        new_ord = pos.pop("pending_new_order")
                        self.active_position = None
                        self._dispatch_queued_order(new_ord, "接力開倉")
                    else:
                        self.active_position = None
            else:
                if "pending_new_order" in pos:
                    new_ord = pos.pop("pending_new_order")
                    self.active_position = None
                    self._dispatch_queued_order(new_ord, "接力開倉")
                else:
                    self.active_position = None

        elif stage_type == "TP1":
            pos["pnl_stage1"] = pos.get("pnl_stage1", 0.0) + net_pnl
            self._remove_closed_entry_basis(pos, entry_p, req_lots)
            if self.mode == "shioaji":
                remaining = int(pos.get("entry_filled_lots", 0) or 0)
            else:
                remaining = max(0, int(pos.get("remaining_lots", pos.get("lots", 2))) - req_lots)
            pos["remaining_lots"] = remaining
            if remaining > 0:
                pos["stage"] = 2
                pos["sl"] = pos.get("real_entry_price", pos["entry_price"])
                pos["sl2"] = pos["sl"]
                status_line = f"🛡️ <b>風控狀態</b>：剩餘 {remaining} 口停損已移至保本\n"
            else:
                status_line = "🛡️ <b>風控狀態</b>：實有部位已全數平倉結算\n"

            msg = (
                f"🎉 <b>[SMC 平倉戰報 - 部分停利]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期微/小台 ({contract_label})\n"
                f"<b>交易方向</b>：{dir_label}\n"
                f"<b>平倉時間</b>：{dt_str}\n"
                f"<b>平倉原因</b>：{reason}\n\n"
                f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
                f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
                f"<b>平倉部位</b>：{req_lots} 口 (落袋為安)\n"
                f"<b>本次盈虧</b>：<code>{net_pnl:+,.0f} NTD</code>\n\n"
                f"{status_line}"
                f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
            )
            logger.signal(f"平倉戰報 (TP1): {net_pnl:+,.0f} NTD")
            send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

            if remaining <= 0:
                if "pending_new_order" in pos:
                    new_ord = pos.pop("pending_new_order")
                    self.active_position = None
                    self._dispatch_queued_order(new_ord, "接力開倉")
                else:
                    self.active_position = None

        elif stage_type in ("FINAL", "REVERSE"):
            tot_pnl = pos.get("pnl_stage1", 0.0) + net_pnl
            msg = (
                f"🎯 <b>[SMC 平倉戰報 - 最終結算]</b>\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"<b>交易標的</b>：台指期微/小台 ({contract_label})\n"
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

            if stage_type == "REVERSE" and "pending_reverse_order" in pos:
                rev = pos.pop("pending_reverse_order")
                if "pending_new_order" in pos:
                    dropped = pos.pop("pending_new_order")
                    logger.warning(
                        f"⚠️ 反手平倉完成，捨棄排隊中的訊號（{dropped['direction']} @ {dropped['entry_price']}）。"
                    )
                self.active_position = None
                self._dispatch_queued_order(rev, "反手開倉", default_lots=2, default_level=2)
            elif stage_type == "FINAL" and "pending_new_order" in pos:
                new_ord = pos.pop("pending_new_order")
                self.active_position = None
                self._dispatch_queued_order(new_ord, "接力開倉")
            else:
                self.active_position = None

    def _dispatch_queued_order(
        self, ord_info: Dict[str, Any], label: str, default_lots: int = 2, default_level: int = 1
    ) -> None:
        """在送出接力或反手新倉前檢查最新價格與極端跳空保護。"""
        gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
        latest_p = self._latest_price()
        if latest_p is not None and abs(latest_p - ord_info["entry_price"]) > gap_limit:
            skip_msg = (
                f"⏸️ [{label}跳空取消] 最新價 {latest_p:.1f} 距離進場價 {ord_info['entry_price']:.1f} "
                f"超過 {gap_limit:.0f} 點，放棄本次{label}。"
            )
            logger.warning(skip_msg)
            send_telegram_notification(skip_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
            return

        lots = int(ord_info.get("lots", default_lots))
        sig_lvl = int(ord_info.get("signal_level", default_level))
        logger.info(f"🚀 [{label}] 平倉結算完成，送出 {ord_info['direction']} {lots} 口新倉")
        self._place_simulated_2stage_order(
            ord_info["direction"],
            ord_info["entry_price"],
            ord_info["sl_price"],
            ord_info["tp1_price"],
            signal_level=sig_lvl,
            lots=lots,
            sl2_price=ord_info.get("sl2_price"),
            tp2_price=ord_info.get("tp2_price"),
            current_price=latest_p,
        )

    def _run_mock(self):
        """模擬實時監控。"""
        logger.info(f"{C_CYAN}啟動模擬實時監控 (1M K線加速為每 10 秒一根)...{C_RESET}")
        logger.info(f"{C_YELLOW}開始接收模擬報價，按下 Ctrl+C 結束監控。{C_RESET}")
        logger.info("=" * 70)

        with self._lock:
            last_price = self.history_1m[-1]["close"] if self.history_1m else 20000.0

        while True:
            dt = datetime.datetime.now()
            tick_change = np.random.normal(0, 2.0)
            price = round(last_price + tick_change, 1)
            vol = int(np.random.randint(10, 50))
            self._process_new_tick(price, vol, dt)
            last_price = price
            time.sleep(2)

    def _process_new_tick(self, price: float, vol: int, dt: Any):
        """處理即時報價並合建成 1M K 線；shioaji 模式正規化為整分 bar-START。"""
        if isinstance(dt, str):
            dt = pd.to_datetime(dt).to_pydatetime()
        elif hasattr(dt, "to_pydatetime"):
            dt = dt.to_pydatetime()
        elif not isinstance(dt, datetime.datetime):
            dt = datetime.datetime.now()

        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)

        with self._lock:
            self.last_tick_time = datetime.datetime.now()

            # 休市與盤後試撮時段 (13:45-15:00, 05:00-08:45)：強制將前盤殘留 K 棒歸檔後離開
            if self._is_off_hours(dt):
                if self.current_bar_1m is not None:
                    self._flush_current_bar_on_session_close(dt, allow_isq=True)
                return

            time_step = 10 if self.mode == "mock" else 60
            bar_ts = dt.replace(second=0, microsecond=0) if time_step == 60 else dt

            if self.current_bar_1m is not None and bar_ts < self.current_bar_1m["ts"]:
                logger.warning(
                    f"⚠️ 收到時間倒退的 tick（{dt.strftime('%H:%M:%S.%f')} 早於目前 K 線 "
                    f"{self.current_bar_1m['ts'].strftime('%H:%M:%S.%f')}），已略過。"
                )
                return

            if self.current_bar_1m is None:
                self.current_bar_1m = {
                    "ts": bar_ts,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": vol,
                }
                logger.info(f"⚡ [開始新 K 線] {bar_ts.strftime('%H:%M:%S')} | 成交價: {C_BOLD}{price}{C_RESET} | 量: {vol}")
                self._match_mock_pending_entry(price)
                if self.tick_exit_enabled:
                    self._check_tick_settlement(price, dt)
            else:
                cb = self.current_bar_1m
                if time_step == 60:
                    is_new_bar = bar_ts != cb["ts"]
                else:
                    time_diff = (dt - cb["ts"]).total_seconds()
                    is_new_bar = (dt.minute != cb["ts"].minute) or (time_diff >= time_step)

                if not is_new_bar:
                    cb["high"] = max(cb["high"], price)
                    cb["low"] = min(cb["low"], price)
                    cb["close"] = price
                    cb["volume"] += vol
                    ts_str = dt.strftime("%H:%M:%S")
                    print(
                        f"\r⚡ [即時報價] {ts_str} | 現價: {price:.1f} | 單量: {vol} | K線 (高:{cb['high']:.1f} 低:{cb['low']:.1f})",
                        end="",
                        flush=True,
                    )
                    self._match_mock_pending_entry(price)
                    if self.tick_exit_enabled:
                        self._check_tick_settlement(price, dt)
                else:
                    print("\n")
                    self._merge_bars_into_history([cb])
                    self.current_bar_1m = {
                        "ts": bar_ts,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "volume": vol,
                    }
                    # 先完成舊 K 棒收盤分析與既有部位結算，再以新 K 棒首筆 Tick 撮合限價掛單，避免新開倉遭舊 K 棒誤觸平倉
                    self._analyze_and_print_state()
                    self._match_mock_pending_entry(price)
                    if self.tick_exit_enabled:
                        self._check_tick_settlement(price, dt)

    def _match_mock_pending_entry(self, price: float) -> None:
        """模擬模式下的限價掛單撮合。"""
        if self.mode == "mock" and self.pending_entry_order is not None:
            o = self.pending_entry_order
            if (o["direction"] == "LONG" and price <= o["entry_price"]) or (
                o["direction"] == "SHORT" and price >= o["entry_price"]
            ):
                fill_p = float(o["entry_price"])
                self._activate_pending_entry_on_deal(fill_p, int(o["lots"]), None)
                pos = self.active_position
                if pos is not None:
                    self._send_open_report_if_needed(pos, fill_p)
                logger.info(f"✅ [Mock Limit] 限價單已觸發成交: {o['direction']} @ {fill_p}")

    def _cancel_pending_entry_order(self, reason: str) -> None:
        """撤銷尚未成交之限價掛單（shioaji 模式下同步呼叫 api.cancel_order）。"""
        pending = self.pending_entry_order
        if pending is None:
            return
        if self.mode == "shioaji" and self.api is not None and pending.get("trade") is not None:
            try:
                self.api.cancel_order(pending["trade"])
            except Exception as e:
                logger.warning(f"撤銷限價單失敗 ({reason}): {e}")
        logger.info(f"🗑️ [撤銷限價單] {pending['direction']} @ {pending['entry_price']:.1f} | 原因: {reason}")
        self.pending_entry_order = None
        self.mock_pending_order = None

    def _analyze_and_print_state(self, trigger_actions: bool = True):
        """對當前歷史 K 線數據進行 SMC 特徵辨識，並對齊 Backtester 執行訊號與風控管理。"""
        with self._lock:
            if not self.history_1m:
                return
            df_1m = pd.DataFrame(self.history_1m)

            rule = "50s" if self.mode == "mock" else "5min"
            df_5m = (
                df_1m.resample(rule, on="ts")
                .agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                })
                .dropna()
                .reset_index()
            )

            df_5m_proc = self.detector.process_5m_structure(df_5m)
            df_1m_proc = self.detector.process_1m_signals(df_1m, df_5m_proc)

            last_bar = df_1m_proc.iloc[-1]
            ts_str = last_bar["ts"].strftime("%H:%M:%S")
            price = float(last_bar["close"])
            trend_5m = last_bar["trend_5m"]

            bar_time = last_bar["ts"].time()
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second

            # K 棒收盤推進未成交限價掛單之計數與逾時/ISQ撤單
            if trigger_actions and self.pending_entry_order is not None:
                self.pending_entry_order["bars_pending"] = self.pending_entry_order.get("bars_pending", 0) + 1
                if self.isq_mode and (self.isq_start_sec <= bar_sec <= self.isq_end_sec):
                    self._cancel_pending_entry_order("進入當沖強平時段")
                elif self.pending_entry_order["bars_pending"] > self.max_pending_bars:
                    self._cancel_pending_entry_order(f"超過 {self.max_pending_bars} 根 K 棒未成交")

            if trigger_actions:
                self._check_position_settlement(last_bar)

            # 星等優先序對齊 Backtester：3★ CISD > 2★ MSS > 1★ Sweep
            has_signal = False
            signal_level = 0
            signal_direction: Optional[str] = None
            signal_tg_name = ""
            signal_str = f"{C_BOLD}無特殊信號{C_RESET}"

            if last_bar["cisd_bullish"]:
                signal_str = f"{C_GREEN}{C_BOLD}★★★ [價格交付改變] CISD Bullish 爆量突破對立 OB！{C_RESET}"
                signal_tg_name = "★★★ [價格交付改變] CISD Bullish 爆量突破 (多頭訊號)！"
                has_signal, signal_level, signal_direction = True, 3, "LONG"
            elif last_bar["cisd_bearish"]:
                signal_str = f"{C_RED}{C_BOLD}★★★ [價格交付改變] CISD Bearish 爆量跌破對立 OB！{C_RESET}"
                signal_tg_name = "★★★ [價格交付改變] CISD Bearish 爆量跌破 (空頭訊號)！"
                has_signal, signal_level, signal_direction = True, 3, "SHORT"
            elif last_bar["mss_bullish"]:
                signal_str = f"{C_GREEN}{C_BOLD}★★ [結構轉換] MSS Bullish 確立！趨勢轉多{C_RESET}"
                signal_tg_name = "★★ [結構轉換] MSS Bullish 確立 (多頭訊號)！"
                has_signal, signal_level, signal_direction = True, 2, "LONG"
            elif last_bar["mss_bearish"]:
                signal_str = f"{C_RED}{C_BOLD}★★ [結構轉換] MSS Bearish 確立！趨勢轉空{C_RESET}"
                signal_tg_name = "★★ [結構轉換] MSS Bearish 確立 (空頭訊號)！"
                has_signal, signal_level, signal_direction = True, 2, "SHORT"
            elif last_bar["sweep_low"]:
                signal_str = f"{C_GREEN}{C_BOLD}★ [流動性掠奪] Sweep Low 形成！(買方防守){C_RESET}"
                signal_tg_name = "★ [流動性掠奪] Sweep Low 形成 (多頭訊號)！"
                has_signal, signal_level, signal_direction = True, 1, "LONG"
            elif last_bar["sweep_high"]:
                signal_str = f"{C_RED}{C_BOLD}★ [流動性掠奪] Sweep High 形成！(賣方防守){C_RESET}"
                signal_tg_name = "★ [流動性掠奪] Sweep High 形成 (空頭訊號)！"
                has_signal, signal_level, signal_direction = True, 1, "SHORT"

            bull_ob = (
                f"[{last_bar['bullish_ob_low']} - {last_bar['bullish_ob_high']}]"
                if not np.isnan(last_bar["bullish_ob_low"])
                else "無"
            )
            bear_ob = (
                f"[{last_bar['bearish_ob_low']} - {last_bar['bearish_ob_high']}]"
                if not np.isnan(last_bar["bearish_ob_low"])
                else "無"
            )
            bull_fvg = (
                f"[{last_bar['bullish_fvg_low']} - {last_bar['bullish_fvg_high']}]"
                if not np.isnan(last_bar["bullish_fvg_low"])
                else "無"
            )
            bear_fvg = (
                f"[{last_bar['bearish_fvg_low']} - {last_bar['bearish_fvg_high']}]"
                if not np.isnan(last_bar["bearish_fvg_low"])
                else "無"
            )

            trend_color = C_GREEN if trend_5m == "BULLISH" else (C_RED if trend_5m == "BEARISH" else C_RESET)
            logger.info(f"[{ts_str}] 價格: {C_BOLD}{price}{C_RESET} | 大結構趨勢 (5M): {trend_color}{C_BOLD}{trend_5m}{C_RESET}")
            logger.info(f"       即時信號 : {signal_str}")
            logger.info(f"       多頭 OB  : {C_GREEN}{bull_ob}{C_RESET} | 空頭 OB  : {C_RED}{bear_ob}{C_RESET}")
            logger.info(f"       多頭 FVG : {C_GREEN}{bull_fvg}{C_RESET} | 空頭 FVG : {C_RED}{bear_fvg}{C_RESET}")
            logger.info("-" * 70)

            if has_signal and not trigger_actions:
                logger.info("       （初始結構運算偵測到訊號條件，但因使用舊快取資料，已略過通知與下單）")
                return

            if not (has_signal and trigger_actions):
                return

            # 當沖強平期間禁止新開倉與加碼
            if self.isq_mode and (self.isq_start_sec <= bar_sec <= self.isq_end_sec):
                logger.info(f"       🚫 [訊號過濾] 當沖強平時段 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})，略過開倉")
                return

            if self.time_filter and not (self.entry_start_sec <= bar_sec <= self.entry_end_sec):
                logger.info(f"       🚫 [訊號過濾] 非進場時段 ({ENTRY_WINDOW_START}-{ENTRY_WINDOW_END})，略過新開倉/加碼")
                return

            is_volatile = bool(last_bar.get("is_volatile", True))
            if not is_volatile:
                logger.info("       🚫 [訊號過濾] 波動率不足 (is_volatile=False)，略過本次訊號")
                return

            is_bullish_signal = signal_direction == "LONG"
            is_bearish_signal = signal_direction == "SHORT"

            if is_bullish_signal and trend_5m != "BULLISH":
                logger.info(f"       🚫 [訊號過濾] 5M大趨勢未對齊 (trend_5m={trend_5m})，多頭訊號略過")
                return
            if is_bearish_signal and trend_5m != "BEARISH":
                logger.info(f"       🚫 [訊號過濾] 5M大趨勢未對齊 (trend_5m={trend_5m})，空頭訊號略過")
                return

            # 對手方向掛單撤銷（對齊 Backtester._process_runner_and_reverse）
            if self.pending_entry_order is not None and self.pending_entry_order["direction"] != signal_direction:
                self._cancel_pending_entry_order("出現反向 5M 對齊訊號")

            # 最低進場訊號星級過濾（僅針對新進場／加碼，不影響平倉或反向出場）
            if signal_level < self.min_signal_level:
                logger.info(
                    f"       🚫 [訊號過濾] 訊號星級 ({signal_level}★) 低於門檻 min_signal_level={self.min_signal_level}★，略過新開倉/加碼"
                )
                return

            dt_str = last_bar["ts"].strftime("%Y-%m-%d %H:%M:%S")
            if is_bullish_signal:
                ob_low = last_bar["bullish_ob_low"]
                ob_high = last_bar["bullish_ob_high"]
                conf_sl = last_bar.get("confirmed_sl_1m", np.nan)
                leg_low = last_bar.get("leg_low_1m", np.nan)
                entry_price = float(ob_high) if (self.entry_mode == "limit" and not np.isnan(ob_high)) else price
                sl_base = (
                    float(ob_low)
                    if not np.isnan(ob_low)
                    else (float(conf_sl) if not np.isnan(conf_sl) else (float(leg_low) if not np.isnan(leg_low) else price - 15.0))
                )
                sl2_base = float(leg_low) if not np.isnan(leg_low) else sl_base
                dist1 = max(self.min_sl_points, min(self.max_sl_points, entry_price - sl_base))
                dist2 = max(self.min_sl_points, min(self.max_sl_points, entry_price - sl2_base))
                sl1_price = entry_price - dist1
                sl2_price = min(entry_price - dist2, sl1_price) if self.sl_mode == "two_stage" else sl1_price
                tp1_price = entry_price + dist1 * self.tp1_rr
                tp2_price = entry_price + dist1 * self.default_rr
                logger.signal(f"訊號觸發，發送 Telegram 即時監控通知 (ID: {TELEGRAM_SIGNAL_CHAT_ID}): {signal_tg_name}")
                self._handle_signal_action(
                    "LONG", signal_level, signal_tg_name, entry_price, sl1_price, tp1_price,
                    price, dt_str, trend_5m, sl2_price=sl2_price, tp2_price=tp2_price
                )
            else:
                ob_high = last_bar["bearish_ob_high"]
                ob_low = last_bar["bearish_ob_low"]
                conf_sh = last_bar.get("confirmed_sh_1m", np.nan)
                leg_high = last_bar.get("leg_high_1m", np.nan)
                entry_price = float(ob_low) if (self.entry_mode == "limit" and not np.isnan(ob_low)) else price
                sl_base = (
                    float(ob_high)
                    if not np.isnan(ob_high)
                    else (float(conf_sh) if not np.isnan(conf_sh) else (float(leg_high) if not np.isnan(leg_high) else price + 15.0))
                )
                sl2_base = float(leg_high) if not np.isnan(leg_high) else sl_base
                dist1 = max(self.min_sl_points, min(self.max_sl_points, sl_base - entry_price))
                dist2 = max(self.min_sl_points, min(self.max_sl_points, sl2_base - entry_price))
                sl1_price = entry_price + dist1
                sl2_price = max(entry_price + dist2, sl1_price) if self.sl_mode == "two_stage" else sl1_price
                tp1_price = entry_price - dist1 * self.tp1_rr
                tp2_price = entry_price - dist1 * self.default_rr
                logger.signal(f"訊號觸發，發送 Telegram 即時監控通知 (ID: {TELEGRAM_SIGNAL_CHAT_ID}): {signal_tg_name}")
                self._handle_signal_action(
                    "SHORT", signal_level, signal_tg_name, entry_price, sl1_price, tp1_price,
                    price, dt_str, trend_5m, sl2_price=sl2_price, tp2_price=tp2_price
                )

    def _handle_signal_action(
        self,
        direction: str,
        signal_level: int,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        price: float,
        dt_str: str,
        trend_5m: str,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
    ):
        """依目前持倉與訊號星級決定開新倉、接力、加碼（僅限 1★ 倉且未曾加碼）或反手。"""
        with self._lock:
            pos = self.active_position
            p_int = int(round(price))
            e_int = int(round(entry_price))
            sl_int = int(round(sl_price))
            if self.tp_mode == "single":
                tp_int = int(round(tp2_price if tp2_price is not None else tp1_price))
                tp_label = "TP"
            else:
                tp_int = int(round(tp1_price))
                tp_label = "TP1"
            dir_label = (
                f"{'多單限價買' if self.entry_mode == 'limit' else '多單市價買'}"
                if direction == "LONG"
                else f"{'空單限價賣' if self.entry_mode == 'limit' else '空單市價賣'}"
            )

            pure_signal_text = (
                f"觸發時間：{dt_str}\n"
                f"最新價格：{p_int}\n"
                f"大結構趨勢 (5M)：{trend_5m}\n"
                f"🚨 訊號類型：{signal_tg_name}\n"
            )
            if self.sl_mode == "two_stage" and sl2_price is not None and not np.isnan(sl2_price):
                pure_signal_text += f"💡 {dir_label}：{e_int} | SL1：{sl_int} | SL2：{int(round(sl2_price))} | {tp_label}：{tp_int}"
            else:
                pure_signal_text += f"💡 {dir_label}：{e_int} | SL：{sl_int}  | {tp_label}：{tp_int}"
            send_telegram_notification(pure_signal_text, chat_id=TELEGRAM_SIGNAL_CHAT_ID)

            is_closing = False
            if pos and "pending_close" in pos:
                if pos["pending_close"]["stage_type"] in ("SL", "FINAL", "REVERSE"):
                    is_closing = True

            if pos is None or is_closing:
                gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
                if self.entry_mode == "market" and abs(price - entry_price) > gap_limit:
                    skip_msg = f"⏸️ [極端跳空過濾] 現價 {p_int} 距離委託價過遠（>{gap_limit:.0f}點），略過本次下單。"
                    logger.info(skip_msg)
                    send_telegram_notification(skip_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)
                    return

                if is_closing:
                    pos["pending_new_order"] = {
                        "direction": direction,
                        "entry_price": entry_price,
                        "sl_price": sl_price,
                        "tp1_price": tp1_price,
                        "tp2_price": tp2_price,
                        "signal_level": signal_level,
                        "sl2_price": sl2_price,
                        "lots": 2,
                    }
                    logger.info(
                        f"🔄 [排隊進場] 舊倉正在平倉中，已將 {signal_level}★ {direction} 新訊號加入等待列，待平倉完成後自動進場。"
                    )
                else:
                    if self.pending_entry_order is not None:
                        if self.pending_entry_order["direction"] == direction:
                            logger.info("⏸️ 已有同方向限價掛單等待成交中，略過重複掛單。")
                            return
                        self._cancel_pending_entry_order("替換為反向新訊號")
                    self._place_simulated_2stage_order(
                        direction,
                        entry_price,
                        sl_price,
                        tp1_price,
                        signal_level=signal_level,
                        lots=2,
                        sl2_price=sl2_price,
                        tp2_price=tp2_price,
                        current_price=price,
                    )
                return

            if "pending_close" in pos:
                logger.info(
                    f"⏸️ 持倉正在部分平倉中（{pos['pending_close']['stage_type']}），偵測到 {signal_level}★ 新訊號略過覆蓋。"
                )
                return

            if pos.get("pending_addon") is not None:
                logger.info("⏸️ 已有加碼委託等待成交回報中，略過重複覆蓋。")
                return

            # 同向加碼：嚴格限制僅 1★ 部位、尚未加碼過、且收到 2★+ 訊號
            if direction == pos["direction"]:
                if self.add_on_mode and pos.get("signal_level") == 1 and signal_level >= 2 and pos.get("addon_count", 0) == 0:
                    self._add_on_position(
                        direction,
                        signal_tg_name,
                        entry_price,
                        sl_price,
                        tp1_price,
                        dt_str,
                        sl2_price,
                        tp2_price,
                        new_signal_level=signal_level,
                    )
                else:
                    logger.info(
                        f"⏸️ 已持倉中（{pos['direction']}／{pos.get('signal_level', '?')}★／加碼次數={pos.get('addon_count', 0)}），"
                        f"不符合 1★ 單次加碼條件，略過 {signal_level}★ 同向訊號。"
                    )
                return

            # 反向覆蓋：2★+ 訊號觸發全平反手（標準 2 口）
            if signal_level >= 2:
                self._reverse_position(
                    direction, signal_tg_name, entry_price, sl_price, tp1_price, dt_str, price, sl2_price, tp2_price
                )
                return

            logger.info(
                f"⏸️ 已持倉中（{pos['direction']}／{pos.get('signal_level', '?')}★開倉），偵測到 {signal_level}★ 新訊號但不符合覆蓋條件，略過。"
            )
            skip_text = (
                f"觸發時間：{dt_str}\n"
                f"最新價格：{p_int}\n"
                f"🚨 訊號類型：{signal_tg_name}\n"
                f"⏸️ 已持倉不開新倉"
            )
            send_telegram_notification(skip_text, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def _add_on_position(
        self,
        direction: str,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        dt_str: str,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        new_signal_level: int = 2,
    ):
        """1★ 持倉收到 2★+ 同向訊號時加碼 1 口，修正 SL1/TP1 狀態並支援失敗回滾。"""
        pos = self.active_position
        if not pos:
            return
        add_lots = 1
        old_lots = int(pos.get("remaining_lots", pos.get("lots", 2)))

        if old_lots + add_lots > self.max_position_lots:
            logger.info(f"⏸️ [加碼上限] 目前 {old_lots} 口，達到最多 {self.max_position_lots} 口，略過本次加碼。")
            return

        current_entry = pos.get("real_entry_price", pos["entry_price"])
        combined_entry = (current_entry * old_lots + entry_price * add_lots) / (old_lots + add_lots)
        combined_risk_points = abs(combined_entry - sl_price)
        if combined_risk_points > self.max_sl_points:
            logger.info(
                f"⏸️ [加碼風險上限] 加碼後均價 {combined_entry:.1f} 到新停損 {sl_price:.1f} "
                f"相差 {combined_risk_points:.1f} 點，超過 {self.max_sl_points:.0f} 點，略過加碼。"
            )
            return

        # 儲存加碼前快照，供委託失敗/拒單時完整還原
        pos["_pre_addon_snapshot"] = {
            "lots": pos.get("lots"),
            "remaining_lots": pos.get("remaining_lots", None),
            "stage": pos.get("stage"),
            "sl": pos.get("sl"),
            "sl2": pos.get("sl2"),
            "sl1_hit": pos.get("sl1_hit", False),
            "tp1": pos.get("tp1"),
            "tp2": pos.get("tp2"),
            "signal_level": pos.get("signal_level"),
            "addon_count": pos.get("addon_count", 0),
        }

        new_lots = old_lots + add_lots
        preview_close = math.ceil(new_lots / 2)
        preview_remain = new_lots - preview_close

        pos["stage"] = 1
        pos["sl"] = sl_price
        pos["sl2"] = sl2_price if (sl2_price is not None and not np.isnan(sl2_price)) else sl_price
        pos["sl1_hit"] = False
        pos["tp1"] = tp1_price
        if tp2_price is not None:
            pos["tp2"] = tp2_price
        pos["signal_level"] = int(new_signal_level)

        sl_int = int(round(sl_price))
        tp_int = int(round(tp1_price))
        sl_str = (
            f"SL1: {sl_int} | SL2: {int(round(sl2_price))}"
            if (self.sl_mode == "two_stage" and sl2_price is not None and not np.isnan(sl2_price))
            else f"SL: {sl_int}"
        )
        remain_note = (
            f"下次 TP1 將平 {preview_close} 口、留 {preview_remain} 口續抱"
            if preview_remain > 0
            else f"下次 TP1 將全部 {preview_close} 口出場"
        )
        logger.signal(f"🔼 [2★訊號加倉] {direction} 同方向加碼 {add_lots} 口（{old_lots}→{new_lots} 口），套用新 SL/TP1")
        send_telegram_notification(
            f"🔼 <b>[SMC 加倉通知 - 2★訊號覆蓋1★持倉]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>觸發時間</b>：{dt_str}\n"
            f"<b>訊號類型</b>：{signal_tg_name}\n"
            f"<b>加碼部位</b>：+{add_lots} 口（{old_lots} → {new_lots} 口）\n"
            f"<b>更新 </b>{sl_str}｜<b>更新 TP1</b>：<code>{tp_int}</code>\n"
            f"<b>停利規劃</b>：{remain_note}",
            chat_id=TELEGRAM_SETTLEMENT_CHAT_ID,
        )

        pos["pending_addon"] = {"req_lots": add_lots, "filled_lots": 0, "base_lots": old_lots}

        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                use_limit = self.entry_mode == "limit"
                order = self.api.Order(
                    action=act,
                    price=int(round(entry_price)) if use_limit else 0,
                    quantity=add_lots,
                    order_type=sj.OrderType.ROD,
                    price_type=(
                        (sj.FuturesPriceType.LMT if use_limit else sj.FuturesPriceType.MKT)
                        if hasattr(sj, "FuturesPriceType")
                        else (sj.StockPriceType.LMT if use_limit else sj.StockPriceType.MKT)
                    ),
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="加碼單")
                if pos.get("pending_addon") is not None:
                    pos["pending_addon"]["trade"] = trade
                    pos["pending_addon"]["ordno"] = self._extract_trade_id(trade)
                logger.signal("✅ [Shioaji 加碼下單成功] 交易單號等待回報...")
            except Exception as e:
                snap = pos.pop("_pre_addon_snapshot", None)
                pos.pop("pending_addon", None)
                if isinstance(snap, dict):
                    for k, v in snap.items():
                        if v is None and k == "remaining_lots":
                            pos.pop("remaining_lots", None)
                        else:
                            pos[k] = v
                logger.error(f"❌ [Shioaji 加碼下單失敗，已回滾部位]: {str(e)}")
        else:
            msg = {
                "action": "Buy" if direction == "LONG" else "Sell",
                "price": entry_price,
                "quantity": add_lots,
            }
            deal_state = getattr(
                getattr(sc, "OrderState", None),
                "FuturesDeal",
                getattr(getattr(sj, "OrderState", None), "FuturesDeal", 10),
            )
            self._on_order_callback(deal_state, msg)

    def _reverse_position(
        self,
        direction: str,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        dt_str: str,
        price: float,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
    ):
        """2★+ 訊號反方向覆蓋持倉：先全平舊部位，結算後反向開標準 2 口新倉。"""
        pos = self.active_position
        if not pos:
            return
        lots = int(pos.get("remaining_lots", pos.get("lots", 2)))
        pos["pending_reverse_order"] = {
            "direction": direction,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "sl2_price": sl2_price,
            "tp1_price": tp1_price,
            "tp2_price": tp2_price,
            "signal_level": 2,
            "lots": 2,
        }
        self._send_close_order(lots, "REVERSE", f"🔄 偵測到反方向 2★+ 訊號（{signal_tg_name}），強制平倉反手")

    def _place_simulated_2stage_order(
        self,
        direction: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        signal_level: int = 1,
        lots: int = 2,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        current_price: Optional[float] = None,
    ):
        """依 entry_mode 送出限價 (ROD+LMT) 或市價 (ROD+MKT) 委託，確保回呼抵達前不誤建幽靈部位。"""
        gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
        if self.entry_mode == "market" and current_price is not None and abs(current_price - entry_price) > gap_limit:
            logger.warning(f"⏸️ [跳空過濾] 現價 {current_price:.1f} 與委託價 {entry_price:.1f} 差距 > {gap_limit:.0f} 點，取消開倉。")
            return

        e_int = int(round(entry_price))
        sl_int = int(round(sl_price))
        if self.tp_mode == "single":
            tp_int = int(round(tp2_price if tp2_price is not None else tp1_price))
            tp_label = "TP"
        else:
            tp_int = int(round(tp1_price))
            tp_label = "TP1"
        mode_tag = "限價" if self.entry_mode == "limit" else "市價"
        contract_label = getattr(self.contract, "code", None) or self.contract_code

        logger.info(
            f"🤖 [{contract_label} {mode_tag}下單觸發] 發起 {lots} 口 {direction} 委託 | "
            f"{mode_tag}: {e_int}, SL: {sl_int}, {tp_label}: {tp_int}"
        )

        pos_data = {
            "direction": direction,
            "entry_price": entry_price,
            "sl": sl_price,
            "sl2": sl2_price if sl2_price is not None else sl_price,
            "sl1_hit": False,
            "tp1": tp1_price,
            "tp2": tp2_price if tp2_price is not None else tp1_price,
            "stage": 1,
            "signal_level": signal_level,
            "lots": lots,
            "target_lots": lots,
            "entry_filled_lots": 0,
            "entry_fill_value": 0.0,
            "entry_notice_sent": False,
            "addon_count": 0,
            "bars_pending": 0,
        }

        if self.entry_mode == "limit":
            self.pending_entry_order = pos_data
            self.mock_pending_order = pos_data
            if self.mode == "mock" or self.api is None or self.contract is None:
                logger.info(f"⏸️ [Mock Limit] 限價單已加入模擬掛單佇列: {direction} @ {e_int}")
                return

            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.api.Order(
                    action=act,
                    price=e_int,
                    quantity=lots,
                    order_type=sj.OrderType.ROD,
                    price_type=sj.FuturesPriceType.LMT if hasattr(sj, "FuturesPriceType") else sj.StockPriceType.LMT,
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="限價進場單")
                if self.pending_entry_order is not None:
                    self.pending_entry_order["trade"] = trade
                    self.pending_entry_order["ordno"] = self._extract_trade_id(trade)
                logger.signal(f"✅ [Shioaji 限價進場委託已送出 @ {e_int}] 等待成交回報...")
            except Exception as e:
                if self.pending_entry_order is pos_data:
                    self.pending_entry_order = None
                    self.mock_pending_order = None
                logger.error(f"❌ [Shioaji 限價進場下單失敗]: {str(e)}")
            return

        # 市價模式
        self.active_position = pos_data
        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.api.Order(
                    action=act,
                    price=0,
                    quantity=lots,
                    order_type=sj.OrderType.ROD,
                    price_type=sj.FuturesPriceType.MKT if hasattr(sj, "FuturesPriceType") else sj.StockPriceType.MKT,
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="市價進場單")
                if self.active_position is pos_data:
                    pos_data["entry_trade"] = trade
                    pos_data["entry_ordno"] = self._extract_trade_id(trade)
                logger.signal("✅ [Shioaji 市價進場委託已送出] 等待成交回報...")
            except Exception as e:
                if self.active_position is pos_data and pos_data.get("entry_filled_lots", 0) == 0:
                    self.active_position = None
                logger.error(f"❌ [Shioaji 市價進場下單失敗]: {str(e)}")
        else:
            msg = {
                "action": "Buy" if direction == "LONG" else "Sell",
                "price": entry_price,
                "quantity": lots,
            }
            deal_state = getattr(
                getattr(sc, "OrderState", None),
                "FuturesDeal",
                getattr(getattr(sj, "OrderState", None), "FuturesDeal", 10),
            )
            self._on_order_callback(deal_state, msg)

    def _calc_pnl(self, entry_price: float, exit_price: float, direction: str, lots: int) -> Tuple[float, float]:
        """依小/微台點值、來回手續費與 TAIFEX 期交稅計算淨點數與淨損益 (NTD)。"""
        point_value = float(getattr(_cfg, "FUTURES_POINT_VALUE", 50.0))
        tax_rate = float(getattr(_cfg, "FUTURES_TAX_RATE", 0.00002))
        commission_per_side = float(getattr(_cfg, "COMMISSION_FEE", COMMISSION_FEE))

        dir_mult = 1 if direction == "LONG" else -1
        # Shioaji 真實/模擬帳戶成交價已含實盤滑價；僅本地 mock 模式額外扣合成滑價
        slippage_pts = 0.0 if (self.mode == "shioaji" and self.api is not None and self.contract is not None) else ROUNDTRIP_SLIPPAGE_PTS
        net_pts = (exit_price - entry_price) * dir_mult - slippage_pts
        tax_cost = (
            round(entry_price * point_value * lots * tax_rate)
            + round(exit_price * point_value * lots * tax_rate)
        ) if tax_rate > 0 else 0.0
        commission_cost = 2.0 * commission_per_side * lots
        net_pnl = net_pts * point_value * lots - commission_cost - tax_cost
        return net_pts, net_pnl

    @staticmethod
    def _remove_closed_entry_basis(pos: dict, entry_price: float, closed_lots: int) -> None:
        """從加權開倉成本基準中移除已部分平倉之部位。"""
        filled_lots = max(0, pos.get("entry_filled_lots", 0) - closed_lots)
        fill_value = max(0.0, pos.get("entry_fill_value", 0.0) - entry_price * closed_lots)
        pos["entry_filled_lots"] = filled_lots
        pos["entry_fill_value"] = fill_value
        if filled_lots:
            pos["real_entry_price"] = fill_value / filled_lots

    # ── 餘額暫存檔管理（帳戶模式隔離 + 原子寫入） ──
    def _init_balance_file(self):
        """初始化獨立帳戶餘額檔；若既有檔案毀損絕不覆寫歸零。"""
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self.balance_file), exist_ok=True)
                if not os.path.exists(self.balance_file):
                    self._atomic_write_json(self.balance_file, {"equity": 0.0, "last_update": ""})
                    logger.info(f"已建立獨立餘額檔 ({os.path.basename(self.balance_file)})，初始值 0")
                else:
                    with open(self.balance_file, "r", encoding="utf-8") as f:
                        json.load(f)
            except Exception as e:
                logger.error(f"檢查/初始化餘額檔失敗 ({self.balance_file})，保留原檔不歸零: {e}")

    @staticmethod
    def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".bal_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _get_balance(self) -> float:
        """讀取餘額；若既有檔案毀損則拋出例外避免誤回 0 覆蓋歷史資料。"""
        with self._lock:
            if not os.path.exists(self.balance_file):
                return 0.0
            with open(self.balance_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data.get("equity", 0.0))

    def _update_balance(self, pnl: float):
        """將淨損益原子性累加入隔離餘額檔；讀檔失敗時中止寫入避免歸零。"""
        with self._lock:
            try:
                current = self._get_balance()
            except Exception as e:
                logger.error(f"❌ 讀取餘額檔失敗，中止寫入以保護歷史餘額不被歸零 ({e})")
                return
            new_balance = current + pnl
            self._atomic_write_json(
                self.balance_file,
                {"equity": new_balance, "last_update": datetime.datetime.now().isoformat()},
            )
            logger.info(f"餘額更新: {current:+,.0f} -> {new_balance:+,.0f} NTD (本次 {pnl:+,.0f})")

    def _send_close_order(self, lots: int, stage_type: str, reason: str) -> bool:
        """送出平倉委託；依實得 entry_filled_lots 限制平倉口數並防呆超平。"""
        pos = self.active_position
        if not pos:
            return False

        if self.mode == "shioaji":
            filled_lots = int(pos.get("entry_filled_lots", 0) or 0)
            if filled_lots <= 0:
                if pos.get("entry_trade") is not None and self.api is not None:
                    try:
                        self.api.cancel_order(pos["entry_trade"])
                    except Exception:
                        pass
                logger.warning(f"⚠️ 進場單尚未有任何口數成交，取消委託並清除本地部位，不送平倉單 ({reason})")
                self.active_position = None
                return False
            if lots > filled_lots:
                logger.warning(f"⚠️ 平倉請求 {lots} 口超過實有 {filled_lots} 口，已鉗制為 {filled_lots} 口避免反手變裸單。")
                lots = filled_lots
                pos["lots"] = filled_lots
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = filled_lots
            # 若原初倉仍有未成交殘單，先嘗試取消
            if pos.get("target_lots") and filled_lots < pos["target_lots"] and pos.get("entry_trade") is not None and self.api is not None:
                try:
                    self.api.cancel_order(pos["entry_trade"])
                except Exception:
                    pass
            # 若仍有未成交之在途加碼單（例如 limit 模式下加碼限價單尚未成交即觸發收棒或價格平倉），先撤單避免平倉後變裸單
            addon_info = pos.get("pending_addon")
            if addon_info is not None:
                if addon_info.get("trade") is not None and self.api is not None:
                    try:
                        self.api.cancel_order(addon_info["trade"])
                        logger.info(f"🗑️ [平倉前撤銷在途加碼單] 已取消尚未成交的加碼委託 ({reason})")
                    except Exception as e:
                        logger.warning(f"撤銷在途加碼委託失敗 ({reason}): {e}")
                if addon_info.get("ordno"):
                    pos.setdefault("_cancelled_addon_ordnos", set()).add(addon_info["ordno"])
                pos.pop("pending_addon", None)
                pos.pop("_pre_addon_snapshot", None)

        if lots <= 0:
            return False

        pos["pending_close"] = {
            "req_lots": lots,
            "filled_lots": 0,
            "total_value": 0.0,
            "stage_type": stage_type,
            "reason": reason,
        }

        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Sell if pos["direction"] == "LONG" else sj.Action.Buy
                order = self.api.Order(
                    action=act,
                    price=0,
                    quantity=lots,
                    order_type=sj.OrderType.ROD,
                    price_type=sj.FuturesPriceType.MKT if hasattr(sj, "FuturesPriceType") else sj.StockPriceType.MKT,
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="平倉單")
                if "pending_close" in pos:
                    pos["pending_close"]["ordno"] = self._extract_trade_id(trade)
                logger.signal(f"✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: {reason})")
                return True
            except Exception as e:
                pos.pop("pending_close", None)
                if stage_type == "SL1":
                    pos["sl1_hit"] = False
                logger.error(f"❌ [Shioaji 平倉單下單失敗]: {str(e)}")
                send_telegram_notification(
                    f"🚨 <b>[Shioaji 平倉委託失敗警報]</b>\n"
                    f"━━━━━━━━━━━━━━━━━━\n"
                    f"<b>原因</b>：{reason}\n"
                    f"<b>口數</b>：{lots} 口\n"
                    f"<b>錯誤訊息</b>：<code>{str(e)}</code>\n"
                    f"⚠️ 已自動解除 pending 鎖定，系統後續將繼續監控並嘗試平倉。",
                    chat_id=TELEGRAM_SETTLEMENT_CHAT_ID,
                )
                return False
        else:
            sim_price = pos["entry_price"]
            if stage_type in ("SL", "SL1") or "SL" in reason:
                sim_price = (
                    pos.get("sl2", pos.get("sl", pos["entry_price"]))
                    if "SL2" in reason
                    else pos.get("sl", pos["entry_price"])
                )
            elif stage_type == "TP1" or "TP1" in reason:
                sim_price = pos.get("tp1", pos["entry_price"])
            elif "單一停利" in reason or "目標" in reason or "TP" in reason:
                sim_price = pos.get("tp2", pos.get("tp1", pos["entry_price"]))
            else:
                latest_p = self._latest_price()
                if latest_p is not None:
                    sim_price = latest_p
            if pd.isna(sim_price):
                latest_p = self._latest_price()
                if latest_p is not None:
                    sim_price = latest_p

            msg = {
                "action": "Sell" if pos["direction"] == "LONG" else "Buy",
                "price": sim_price,
                "quantity": lots,
            }
            deal_state = getattr(
                getattr(sc, "OrderState", None),
                "FuturesDeal",
                getattr(getattr(sj, "OrderState", None), "FuturesDeal", 10),
            )
            self._on_order_callback(deal_state, msg)
            return True

    def _evaluate_price_exits(
        self, high: float, low: float, ref_dt: datetime.datetime, is_tick: bool = False
    ) -> bool:
        """檢查並執行價格與時段觸發之平倉（ISQ、SL2/SL1、TP1/單一TP、Stage 2 保本價）。
        若已觸發平倉或無須後續結構檢查則回傳 True；若為 Stage 2 且未觸及保本價則回傳 False 供收棒檢查反向結構。
        """
        pos = self.active_position
        if pos is None or "pending_close" in pos:
            return True

        if is_tick:
            if self.mode == "shioaji" and int(pos.get("entry_filled_lots", 0) or 0) <= 0:
                return True
            if pos.get("pending_addon") is not None:
                return True

        filled_lots = int(pos.get("entry_filled_lots", 0) or 0)
        use_filled = self.mode == "shioaji" and filled_lots > 0

        if self.isq_mode:
            bar_time = ref_dt.time() if hasattr(ref_dt, "time") else ref_dt
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second
            if self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                close_lots = filled_lots if use_filled else int(pos.get("remaining_lots", pos.get("lots", 0)))
                if close_lots > 0:
                    self._send_close_order(
                        close_lots,
                        "FINAL",
                        f"⏰ 當沖強制平倉 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})",
                    )
                return True

        # Shioaji 實盤部分成交時以實得口數為基準，避免對僅成交 1 口的部位拆單造成殘留狀態
        total_lots = filled_lots if use_filled else int(pos.get("lots", 2))
        is_long = pos["direction"] == "LONG"

        if pos["stage"] == 1:
            has_sl2 = (
                self.sl_mode == "two_stage"
                and pos.get("sl2") is not None
                and not pd.isna(pos["sl2"])
            )
            has_distinct_sl2 = has_sl2 and not math.isclose(
                float(pos["sl2"]), float(pos["sl"]), abs_tol=1e-9
            )

            if not pos.get("sl1_hit", False):
                is_sl_hit = (low <= pos["sl"]) if is_long else (high >= pos["sl"])
                if is_sl_hit:
                    is_sl2_also_hit = (
                        ((low <= pos["sl2"]) if is_long else (high >= pos["sl2"]))
                        if has_distinct_sl2
                        else True
                    )
                    if has_distinct_sl2 and not is_sl2_also_hit:
                        close_lots = math.ceil(total_lots / 2)
                        if close_lots >= total_lots:
                            self._send_close_order(total_lots, "SL", "🛑 觸及 SL 停損價 (部位不足，全數停損)")
                        else:
                            pos["sl1_hit"] = True
                            self._send_close_order(close_lots, "SL1", "🛑 觸及 SL1 停損價 (分批停損)")
                        return True
                    reason = (
                        "🛑 觸及 SL2 停損價 (全數停損)"
                        if (has_distinct_sl2 and is_sl2_also_hit)
                        else "🛑 觸及 SL 停損價"
                    )
                    self._send_close_order(total_lots, "SL", reason)
                    return True
            else:
                if has_sl2:
                    is_sl2_hit = (low <= pos["sl2"]) if is_long else (high >= pos["sl2"])
                    if is_sl2_hit:
                        remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                        if remain_lots > 0:
                            self._send_close_order(remain_lots, "FINAL", "🛑 觸及 SL2 停損價 (最終停損)")
                        return True

            if self.tp_mode == "two_stage":
                is_tp1_hit = (high >= pos["tp1"]) if is_long else (low <= pos["tp1"])
                if is_tp1_hit:
                    if pos.get("sl1_hit", False):
                        remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                        if remain_lots > 0:
                            self._send_close_order(remain_lots, "FINAL", "🎯 觸及 TP1 目標 (剩餘部位全平)")
                        return True
                    close_lots = math.ceil(total_lots / 2)
                    remain_lots = total_lots - close_lots
                    stage = "FINAL" if remain_lots <= 0 else "TP1"
                    reason = "🎯 到達 TP1 第一目標 (分批停利)" if remain_lots > 0 else "🎯 到達 TP1 (全平)"
                    self._send_close_order(close_lots, stage, reason)
                    return True
            else:
                tp_target = pos.get("tp2", pos["tp1"])
                if pd.isna(tp_target):
                    tp_target = pos["tp1"]
                is_tp_hit = (high >= tp_target) if is_long else (low <= tp_target)
                if is_tp_hit:
                    remain_lots = int(pos.get("remaining_lots", total_lots))
                    if remain_lots > 0:
                        self._send_close_order(remain_lots, "FINAL", "🎯 觸及單一停利目標 (全平)")
                    return True
            return True

        if pos["stage"] == 2 and self.tp_mode == "two_stage":
            is_be_hit = (low <= pos["sl"]) if is_long else (high >= pos["sl"])
            if is_be_hit:
                remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                if remain_lots > 0:
                    self._send_close_order(remain_lots, "FINAL", "🛑 觸及進場保本價")
                return True
            return False

        return True

    def _check_tick_settlement(self, price: float, dt: datetime.datetime) -> None:
        """盤中逐 Tick 檢查持倉是否觸及 SL1/SL2、TP1/單一TP、保本點或 ISQ 時段。"""
        self._evaluate_price_exits(high=price, low=price, ref_dt=dt, is_tick=True)

    def _check_position_settlement(self, last_bar: Dict[str, Any]):
        """即時檢查持倉之當沖強平、SL1/SL2 停損、TP1 分批停利與 Stage 2 保護性出場。"""
        if self._evaluate_price_exits(
            high=float(last_bar["high"]),
            low=float(last_bar["low"]),
            ref_dt=last_bar["ts"],
            is_tick=False,
        ):
            return

        pos = self.active_position
        if pos is None or "pending_close" in pos:
            return

        total_lots = int(pos.get("lots", 2))
        if pos["stage"] == 2 and self.tp_mode == "two_stage":
            closed = False
            reason = ""
            if pos["direction"] == "LONG":
                if bool(last_bar["mss_bearish"]) or bool(last_bar.get("cisd_bearish", False)) or bool(last_bar["sweep_high"]):
                    reason, closed = "🚨 檢測到反向空頭 SMC 訊號", True
            else:
                if bool(last_bar["mss_bullish"]) or bool(last_bar.get("cisd_bullish", False)) or bool(last_bar["sweep_low"]):
                    reason, closed = "🚨 檢測到反向多頭 SMC 訊號", True

            if closed:
                remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                if remain_lots > 0:
                    self._send_close_order(remain_lots, "FINAL", reason)
