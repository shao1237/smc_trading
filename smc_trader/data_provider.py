import os
import datetime
import numpy as np
import pandas as pd
import shioaji as sj
from smc_trader.config import DATA_CACHE_DIR


def _lookup_contract_in_container(container, key: str):
    """安全自 Shioaji 合約容器取出指定合約，相容 .get()、[] 與屬性存取。"""
    if container is None:
        return None
    if hasattr(container, "get"):
        try:
            c = container.get(key)
            if c is not None:
                return c
        except Exception:
            pass
    try:
        c = container[key]
        if c is not None:
            return c
    except (KeyError, TypeError, IndexError, Exception):
        pass
    try:
        c = getattr(container, key, None)
        if c is not None and not callable(c):
            return c
    except Exception:
        pass
    return None


def _iter_contracts_in_group(group):
    """安全迭代合約群組內的合約物件，相容 dict 與 Shioaji ContractGroup。"""
    if group is None:
        return []
    if isinstance(group, dict):
        return list(group.values())
    if hasattr(group, "values"):
        try:
            return list(group.values())
        except Exception:
            pass
    try:
        return list(group)
    except Exception:
        return []


def resolve_shioaji_contract(api, symbol: str = "MXFR1"):
    """安全取得 Shioaji 期貨合約物件，相容新版字典式 .get() 與舊版屬性存取介面。

    針對 Mini-TAIEX（MXF/MXFR1/MTX/MTXR1）僅搜尋 ["MXF", "MTX"] 群組與
    ["MXFR1", "MTXR1"]，找不到頂多退回最近交割之 MXF* 合約，絕不可退回 TXF/TXFR1。
    僅當呼叫方明確傳入 TXF/TXFR1 時才解析大台合約（歷史資料回補/回測用）。
    """
    if api is None or not hasattr(api, "Contracts"):
        return None

    futures = getattr(api.Contracts, "Futures", None)
    if futures is None:
        return None

    sym = (symbol or "MXFR1").strip()
    sym_upper = sym.upper()
    is_txf_explicit = sym_upper.startswith("TXF")

    if is_txf_explicit:
        group_keys = ["TXF"]
        candidate_symbols = ["TXFR1"] if sym_upper == "TXF" else [sym]
    else:
        group_keys = ["MXF", "MTX"]
        candidate_symbols = []
        if sym_upper not in ("MXF", "MTX"):
            candidate_symbols.append(sym)
        for fallback_sym in ("MXFR1", "MTXR1"):
            if fallback_sym not in candidate_symbols:
                candidate_symbols.append(fallback_sym)

    # 1. 在限定群組內依序尋找目標合約
    for gk in group_keys:
        grp = _lookup_contract_in_container(futures, gk)
        if grp is None:
            continue
        for cand in candidate_symbols:
            c = _lookup_contract_in_container(grp, cand)
            if c is not None:
                code = str(getattr(c, "code", cand)).upper()
                if is_txf_explicit or not code.startswith("TXF"):
                    return c

    # 2. 嘗試直接在 Futures 層級查找目標合約
    for cand in candidate_symbols:
        c = _lookup_contract_in_container(futures, cand)
        if c is not None:
            code = str(getattr(c, "code", cand)).upper()
            if is_txf_explicit or not code.startswith("TXF"):
                return c

    # 3. 若為 Mini-TAIEX 且連續月代碼不可用，最多退回最近交割之 MXF* 合約（絕不退回 TXF）
    if not is_txf_explicit:
        mxf_candidates = []
        for gk in ("MXF", "MTX"):
            grp = _lookup_contract_in_container(futures, gk)
            for item in _iter_contracts_in_group(grp):
                code = str(getattr(item, "code", "")).upper()
                if code.startswith("MXF") and not code.startswith("TXF"):
                    delivery = str(getattr(item, "delivery_date", "") or "99999999")
                    mxf_candidates.append((delivery, code, item))
        if mxf_candidates:
            mxf_candidates.sort(key=lambda x: (x[0], x[1]))
            return mxf_candidates[0][2]

    return None


def normalize_1m_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """冪等將 Shioaji bar-END 1M 時間戳（如 08:46..13:45、15:01..05:00）
    正規化為 bar-START（08:45..13:44、15:00..04:59）。

    若資料已為 bar-START（含模擬盤、MockDataProvider 或已正規化資料），不會重複減 1 分鐘。
    """
    if df is None or df.empty or "ts" not in df.columns:
        return df.copy() if df is not None else pd.DataFrame()

    out = df.copy()
    ts = pd.to_datetime(out["ts"])
    t = ts.dt.time

    all_exact_min = bool((ts.dt.second == 0).all() and (ts.dt.microsecond == 0).all())
    cnt_0845 = int((t == datetime.time(8, 45)).sum())
    cnt_0846 = int((t == datetime.time(8, 46)).sum())
    cnt_1500 = int((t == datetime.time(15, 0)).sum())
    cnt_1501 = int((t == datetime.time(15, 1)).sum())
    cnt_1345 = int((t == datetime.time(13, 45)).sum())
    cnt_0459 = int((t == datetime.time(4, 59)).sum())
    cnt_0500 = int((t == datetime.time(5, 0)).sum())

    # bar-END 特徵：缺少 bar-START 開盤分鐘 (08:45 / 15:00)，卻存在 08:46 / 15:01 或大量 13:45 / 05:00 收盤分鐘
    is_bar_end_dataset = all_exact_min and (
        (cnt_0845 == 0 and (cnt_0846 > 0 or cnt_1345 > 0))
        or (cnt_1500 == 0 and (cnt_1501 > 0 or (cnt_0500 > 0 and cnt_0500 >= max(1, cnt_0459 * 0.5))))
    )

    if is_bar_end_dataset:
        out["ts"] = ts - pd.Timedelta(minutes=1)
        out = out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    elif cnt_1345 > 0 or (cnt_0500 > 0 and cnt_0500 >= max(2, cnt_0459 * 0.5)):
        # 混合秒數資料僅將明顯的 bar-END 收盤殘留點 (13:45:00 / 05:00:00) 退回 1 分鐘
        mask = (ts.dt.second == 0) & (ts.dt.microsecond == 0) & (
            (t == datetime.time(13, 45)) | (t == datetime.time(5, 0))
        )
        out["ts"] = ts.where(~mask, ts - pd.Timedelta(minutes=1))
        out = out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    else:
        out["ts"] = ts

    return out

class DataProvider:
    """資料供應器基類"""
    def __init__(self):
        pass

    def get_1m_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """獲取 1 分鐘線資料，欄位需包含 ['ts', 'open', 'high', 'low', 'close', 'volume']"""
        raise NotImplementedError


class ShioajiDataProvider(DataProvider):
    """永豐金證券 Shioaji API 資料供應器"""
    def __init__(self, api_key: str, secret_key: str, simulation: bool = True):
        super().__init__()
        self.api_key = api_key
        self.secret_key = secret_key
        self.simulation = simulation
        self.api = None

    def _login(self):
        """登入 API"""
        if self.api is not None:
            return True
        
        if not self.api_key or not self.secret_key:
            raise ValueError("Shioaji 登入失敗：未提供 api_key 或 secret_key")
            
        print(f"正在登入 Shioaji API (模擬模式: {self.simulation})...")
        self.api = sj.Shioaji(simulation=self.simulation)
        try:
            self.api.login(api_key=self.api_key, secret_key=self.secret_key, receive_window=60000)
            print("Shioaji 登入成功！")
            return True
        except Exception as e:
            self.api = None
            raise ConnectionError(f"Shioaji 登入過程中發生異常: {str(e)}")

    def _resolve_contract(self, api, symbol: str = "MXFR1"):
        """委派給模組級 resolve_shioaji_contract。"""
        return resolve_shioaji_contract(api, symbol=symbol)

    def get_1m_data(self, start_date: str, end_date: str, symbol: str = "TXFR1") -> pd.DataFrame:
        """
        從 Shioaji API 獲取指定期間的台指期 1M 歷史 K 線
        參數格式: start_date='2026-06-01', end_date='2026-06-30'
        """
        cache_file = os.path.join(DATA_CACHE_DIR, f"shioaji_{symbol}_{start_date}_{end_date}.csv")
        if os.path.exists(cache_file):
            print(f"從快取載入歷史數據: {cache_file}")
            df = pd.read_csv(cache_file)
            df['ts'] = pd.to_datetime(df['ts'])
            return normalize_1m_timestamps(df)

        self._login()
        
        # 尋找期貨合約
        print(f"尋找台指期合約: {symbol}...")
        try:
            target_symbol = "TXFR1" if symbol in ["TXFR1", "TXF"] else symbol
            contract = self._resolve_contract(self.api, target_symbol)
            if contract is None:
                raise ValueError(f"找不到指定的期貨合約: {target_symbol}")
                
            print(f"成功取得合約: {contract.code} - {contract.name}")
            
            # 計算日期區間並切分為多個最大 28 天的區間
            start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")
            
            sub_intervals = []
            curr_start = start_dt
            while curr_start <= end_dt:
                curr_end = min(curr_start + datetime.timedelta(days=28), end_dt)
                sub_intervals.append((curr_start.strftime("%Y-%m-%d"), curr_end.strftime("%Y-%m-%d")))
                curr_start = curr_end + datetime.timedelta(days=1)
                
            print(f"時間區間超過限制，已切分為 {len(sub_intervals)} 個子區間下載...")
            
            all_dfs = []
            for idx, (sub_start, sub_end) in enumerate(sub_intervals):
                print(f"  [{idx+1}/{len(sub_intervals)}] 下載子區間: {sub_start} 至 {sub_end}...")
                try:
                    kbars = self.api.kbars(
                        contract=contract,
                        start=sub_start,
                        end=sub_end
                    )
                except Exception as sub_err:
                    print(f"  警告：子區間 {sub_start} 至 {sub_end} 獲取失敗 ({str(sub_err)})，跳過該區間。")
                    continue
                if not kbars or len(kbars.ts) == 0:
                    print(f"  警告：子區間 {sub_start} 至 {sub_end} 未回傳數據，可能為假日或無開市。")
                    continue
                
                # 轉換為 DataFrame（Shioaji api.kbars 為 bar-END 時間戳，減 1 分鐘轉為 bar-START）
                df_sub = pd.DataFrame({**kbars})
                df_sub['ts'] = pd.to_datetime(df_sub['ts']) - pd.Timedelta(minutes=1)
                df_sub = df_sub.rename(columns={
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Volume': 'volume'
                })
                df_sub = df_sub[['ts', 'open', 'high', 'low', 'close', 'volume']]
                all_dfs.append(df_sub)
                
            if not all_dfs:
                raise ValueError("Shioaji API 未在任何子區間中回傳 K 線數據")
                
            # 合併 DataFrame
            df = pd.concat(all_dfs, ignore_index=True)
            df = df.drop_duplicates(subset=['ts']).sort_values('ts').reset_index(drop=True)
            
            # 存入快取
            df.to_csv(cache_file, index=False)
            print(f"歷史數據已下載並合併存入快取: {cache_file} (共 {len(df)} 筆)")
            return df
            
        except Exception as e:
            raise RuntimeError(f"獲取歷史數據失敗: {str(e)}")


class MockDataProvider(DataProvider):
    """高品質台指期模擬數據生成器，用於測試與展示"""
    def __init__(self, seed: int = 42):
        super().__init__()
        self.seed = seed

    def get_1m_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        生成具備 SMC 特徵的模擬 1M K 線數據。
        時間跨度包含多個交易日，每天 08:45 到 13:45 (台指期一般交易時段，共 300 分鐘)。
        """
        np.random.seed(self.seed)
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # 取得所有交易日 (排除週六週日)
        days = pd.date_range(start=start_dt, end=end_dt, freq='B')
        
        all_dfs = []
        base_price = 20000.0 # 台指期起始點數
        
        print(f"正在生成 {len(days)} 個交易日的模擬 K 線數據...")
        
        for day in days:
            # 每天生成 300 根 1M K 線 (08:45 到 13:45)
            # 建立時間序列
            start_time = datetime.datetime.combine(day.date(), datetime.time(8, 45))
            ts_list = [start_time + datetime.timedelta(minutes=i) for i in range(300)]
            
            # 設計一個有趨勢的日內價格波形（例如：開盤走高 -> 盤整 -> 列取流動性 -> 大反轉 -> BOS 延續）
            # 用幾個不同週期的正弦波，加上隨機雜訊，創造結構
            t = np.linspace(0, 4 * np.pi, 300)
            
            # 日內基本波形：前段走高，中段洗盤跌破，後段大漲 (模擬 Liquidity Sweep + MSS + CISD + BOS)
            trend = 100 * np.sin(t) - 50 * np.sin(2.5 * t) + 150 * (t / (4 * np.pi))
            
            # 加入隨機漫步
            noise = np.cumsum(np.random.normal(0, 3.0, 300))
            
            prices = base_price + trend + noise
            
            opens = []
            highs = []
            lows = []
            closes = []
            volumes = []
            
            for i in range(300):
                p = prices[i]
                prev_c = prices[i-1] if i > 0 else p
                
                # 決定這根 K 棒的開高低收
                o = prev_c + np.random.normal(0, 1.0)
                c = p
                
                # 依開收盤價加入隨機的高低點
                h = max(o, c) + max(0, np.random.exponential(2.0))
                l = min(o, c) - max(0, np.random.exponential(2.0))
                
                # 特殊特徵注入：在特定時間點製造「流動性清掃」與「爆量突破 (CISD)」
                # 假設在第 120 根 K 棒左右（大約 10:45），製造一個向下清掃前低，隨後在第 125 根進行爆量大陽線突破的結構
                if i == 120:  # 流動性清掃：影子極低但實體收高
                    l = min(o, c) - 45.0
                    c = o + 5.0
                    h = c + 2.0
                    vol = np.random.randint(1500, 2500)
                elif i in [121, 122, 123]:  # 快速拉升，形成 FVG
                    o = closes[-1]
                    c = o + 20.0 + np.random.normal(0, 2.0)
                    h = c + np.random.exponential(1.0)
                    l = o - np.random.exponential(1.0)
                    vol = np.random.randint(2000, 3500)  # 爆量
                elif i == 124: # MSS / CISD 確立大陽線
                    o = closes[-1]
                    c = o + 35.0
                    h = c + 1.0
                    l = o - 1.0
                    vol = np.random.randint(4000, 6000)  # 主力爆量推進
                else:
                    # 一般成交量
                    vol = np.random.randint(200, 800)
                    if abs(c - o) > 15:  # 大波動伴隨稍大成交量
                        vol += np.random.randint(500, 1000)
                
                opens.append(round(o, 1))
                highs.append(round(h, 1))
                lows.append(round(l, 1))
                closes.append(round(c, 1))
                volumes.append(vol)
                
            day_df = pd.DataFrame({
                'ts': ts_list,
                'open': opens,
                'high': highs,
                'low': lows,
                'close': closes,
                'volume': volumes
            })
            
            all_dfs.append(day_df)
            # 隔天開盤價繼承前一天收盤價並帶有些微跳空
            base_price = closes[-1] + np.random.normal(0, 15.0)
            
        df_all = pd.concat(all_dfs, ignore_index=True)
        return df_all


def resample_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """
    將 1 分鐘 K 線資料合成 5 分鐘 K 線資料。
    先將輸入時間戳冪等正規化為 bar-START，並排除收盤後零星試撮/溢位分鐘（13:45 / 05:00），
    徹底消除 13:45 / 05:00 偽 5M K 棒。
    """
    df_norm = normalize_1m_timestamps(df_1m)
    if not df_norm.empty and "ts" in df_norm.columns:
        t_norm = pd.to_datetime(df_norm["ts"]).dt.time
        df_norm = df_norm[~((t_norm == datetime.time(13, 45)) | (t_norm == datetime.time(5, 0)))]
    df_5m = df_norm.resample('5min', on='ts').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna().reset_index()
    return df_5m
