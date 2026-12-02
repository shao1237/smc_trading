from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from smc_trader.backtester import Backtester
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
    FUTURES_POINT_VALUE,
    MAX_PENDING_BARS,
    MAX_SL_POINTS,
    MIN_SIGNAL_LEVEL,
    MIN_SL_POINTS,
    SLIPPAGE_POINTS,
    SWING_WINDOW_1M,
    SWING_WINDOW_5M,
    TP1_RR,
    VOLUME_MA_PERIOD,
    VOLUME_MULT,
)
from smc_trader.data_provider import resample_to_5m
from smc_trader.smc_detector import SMCDetector


class StatsValidator:
    """
    SMC 策略高階統計檢定與驗證模組。
    實作 MCPT、Bonferroni 校正、Walk-Forward 分析與 Bootstrap 信賴區間。
    """

    def __init__(
        self,
        default_alpha: float = 0.05,
        point_value: float = FUTURES_POINT_VALUE,
        slippage: float = SLIPPAGE_POINTS,
        commission: float = COMMISSION_FEE,
    ):
        self.default_alpha = default_alpha
        self.point_value = point_value
        self.slippage = slippage
        self.commission = commission

    @staticmethod
    def _group_trades_by_position(trades: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Group split-exit legs by parent position_id (>= 1) when available."""
        has_valid_pos_id = any((t.get("position_id") or 0) >= 1 for t in trades)
        if not has_valid_pos_id:
            return [[t] for t in trades]

        groups: Dict[Any, List[Dict[str, Any]]] = {}
        ungrouped: List[List[Dict[str, Any]]] = []
        for t in trades:
            pid = t.get("position_id") or 0
            if pid >= 1:
                groups.setdefault(pid, []).append(t)
            else:
                ungrouped.append([t])
        return list(groups.values()) + ungrouped

    def run_bootstrap_ci(self, trades: List[Dict[str, Any]], num_bootstrap: int = 2000) -> Dict[str, Any]:
        """
        Bootstrap (拔靴法) 預期收益信賴區間估計。
        當交易含 position_id >= 1 時先依母倉位彙總，避免半口/分批拆單產生自相關低估變異。
        """
        if not trades:
            return {
                'low_ci': 0.0,
                'high_ci': 0.0,
                'mean_pnl': 0.0,
                'passed': False,
                'distribution': []
            }

        groups = self._group_trades_by_position(trades)
        pnls = np.array([sum(t['pnl'] for t in g) for g in groups], dtype=float)
        n = len(pnls)

        rng = np.random.default_rng(42)
        bootstrap_indices = rng.choice(n, size=(num_bootstrap, n), replace=True)
        bootstrap_samples = pnls[bootstrap_indices]
        bootstrap_means = np.mean(bootstrap_samples, axis=1)

        low_ci = np.percentile(bootstrap_means, 2.5)
        high_ci = np.percentile(bootstrap_means, 97.5)
        mean_pnl = np.mean(pnls)
        passed = low_ci > 0.0

        return {
            'low_ci': round(float(low_ci), 1),
            'high_ci': round(float(high_ci), 1),
            'mean_pnl': round(float(mean_pnl), 1),
            'passed': bool(passed),
            'distribution': bootstrap_means.tolist()
        }

    def run_mcpt(self, trades: List[Dict[str, Any]], num_permutations: int = 1000) -> Dict[str, Any]:
        """
        MCPT (蒙地卡羅排列檢定)。
        當交易含 position_id >= 1 時以母倉位為單位隨機翻轉方向，並完整扣除滑價、手續費與期交稅。
        """
        if not trades:
            return {
                'p_value': 1.0,
                'real_profit': 0.0,
                'passed': False,
                'distribution': []
            }

        groups = self._group_trades_by_position(trades)
        real_profit = sum(t['pnl'] for t in trades)

        gross_dollars = []
        total_costs = []
        for grp in groups:
            grp_gross = sum(
                t['gross_points'] * t.get('point_value', self.point_value) * t['qty']
                for t in grp
            )
            grp_cost = sum(
                2.0 * t.get('slippage_points_per_side', self.slippage) * t.get('point_value', self.point_value) * t['qty']
                + t.get('commission_cost', 2.0 * t.get('commission_per_side', self.commission) * t['qty'])
                + t.get('tax_cost', 0.0)
                for t in grp
            )
            gross_dollars.append(abs(grp_gross))
            total_costs.append(grp_cost)

        gross_arr = np.array(gross_dollars, dtype=float)
        cost_arr = np.array(total_costs, dtype=float)
        n_groups = len(groups)

        rng = np.random.default_rng(42)
        random_profits = np.empty(num_permutations, dtype=float)
        for idx in range(num_permutations):
            random_dirs = rng.choice([-1, 1], size=n_groups)
            random_profits[idx] = np.sum(gross_arr * random_dirs - cost_arr)

        p_value = np.sum(random_profits >= real_profit) / num_permutations
        passed = p_value < self.default_alpha

        return {
            'p_value': round(float(p_value), 4),
            'real_profit': round(float(real_profit), 1),
            'passed': bool(passed),
            'distribution': random_profits.tolist()
        }

    def run_bonferroni(self, p_value: float, num_tests: int = 64) -> Dict[str, Any]:
        """
        Bonferroni (邦費羅尼校正)。
        預設對應 64 組網格掃描假設數，避免低估多重檢定懲罰。
        """
        adjusted_alpha = self.default_alpha / num_tests
        passed = p_value < adjusted_alpha

        return {
            'original_alpha': self.default_alpha,
            'adjusted_alpha': round(adjusted_alpha, 4),
            'p_value': p_value,
            'num_tests': num_tests,
            'passed': bool(passed)
        }

    def run_walk_forward(
        self,
        df_1m: pd.DataFrame,
        df_5m: Optional[pd.DataFrame] = None,
        num_folds: int = 3,
        train_ratio: float = 0.7,
        backtester_kwargs: Optional[Dict[str, Any]] = None,
        tp1_candidates: Optional[List[float]] = None,
        rr_candidates: Optional[List[float]] = None,
        detector_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Walk-Forward (向前推進分析)。
        直接呼叫真實 Backtester，於每個 In-Sample fold 尋優 (tp1_rr, default_rr)
        並在對應 Out-Of-Sample fold 評估真實泛化表現。
        """
        if df_1m is None or len(df_1m) == 0:
            return {'avg_is_profit': 0.0, 'avg_oos_profit': 0.0, 'wfe': 0.0, 'passed': False, 'folds': []}

        df_1m_sorted = df_1m.copy()
        df_1m_sorted['ts'] = pd.to_datetime(df_1m_sorted['ts'])
        df_1m_sorted = df_1m_sorted.sort_values('ts').reset_index(drop=True)

        if df_5m is None:
            df_5m_sorted = resample_to_5m(df_1m_sorted)
        else:
            df_5m_sorted = df_5m.copy()
            df_5m_sorted['ts'] = pd.to_datetime(df_5m_sorted['ts'])
            df_5m_sorted = df_5m_sorted.sort_values('ts').reset_index(drop=True)

        n = len(df_1m_sorted)
        fold_size = int(n / (num_folds + 1))
        if fold_size <= 0:
            return {'avg_is_profit': 0.0, 'avg_oos_profit': 0.0, 'wfe': 0.0, 'passed': False, 'folds': []}

        det_kw = {
            'swing_window_5m': SWING_WINDOW_5M,
            'swing_window_1m': SWING_WINDOW_1M,
            'volume_ma_period': VOLUME_MA_PERIOD,
            'volume_mult': VOLUME_MULT,
            'atr_mult': ATR_MULT,
        }
        if detector_kwargs:
            det_kw.update(detector_kwargs)
        detector = SMCDetector(**det_kw)

        base_bt_kw: Dict[str, Any] = {
            'point_value': self.point_value,
            'slippage': self.slippage,
            'commission': self.commission,
            'time_filter': DEFAULT_TIME_FILTER,
            'entry_mode': DEFAULT_ENTRY_MODE,
            'sl_mode': DEFAULT_SL_MODE,
            'tp_mode': DEFAULT_TP_MODE,
            'isq_mode': DEFAULT_ISQ_MODE,
            'add_on_mode': DEFAULT_ADD_ON_MODE,
            'min_signal_level': MIN_SIGNAL_LEVEL,
            'max_pending_bars': MAX_PENDING_BARS,
            'min_sl_points': MIN_SL_POINTS,
            'max_sl_points': MAX_SL_POINTS,
            'tp1_rr': TP1_RR,
            'default_rr': DEFAULT_RR,
        }
        if backtester_kwargs:
            base_bt_kw.update(backtester_kwargs)

        if base_bt_kw.get('tp_mode') == 'single':
            tp1_grid = [tp1_candidates[0]] if tp1_candidates else [base_bt_kw.get('tp1_rr', TP1_RR)]
        else:
            tp1_grid = tp1_candidates if tp1_candidates is not None else [1.5, 2.0, 3.0]
        rr_grid = rr_candidates if rr_candidates is not None else [2.5, 3.0, 3.5]

        is_profits: List[float] = []
        oos_profits: List[float] = []
        folds: List[Dict[str, Any]] = []

        for fold in range(num_folds):
            start_idx = fold * fold_size
            train_end_idx = start_idx + int(fold_size * 2 * train_ratio)
            test_end_idx = start_idx + fold_size * 2
            if test_end_idx > n or train_end_idx <= start_idx or test_end_idx <= train_end_idx:
                break

            df_train_1m = df_1m_sorted.iloc[start_idx:train_end_idx].reset_index(drop=True)
            df_test_1m = df_1m_sorted.iloc[train_end_idx:test_end_idx].reset_index(drop=True)

            train_ts_start, train_ts_end = df_train_1m['ts'].min(), df_train_1m['ts'].max()
            test_ts_start, test_ts_end = df_test_1m['ts'].min(), df_test_1m['ts'].max()

            df_train_5m = df_5m_sorted[
                (df_5m_sorted['ts'] >= train_ts_start) & (df_5m_sorted['ts'] <= train_ts_end)
            ].reset_index(drop=True)
            df_test_5m = df_5m_sorted[
                (df_5m_sorted['ts'] >= test_ts_start) & (df_5m_sorted['ts'] <= test_ts_end)
            ].reset_index(drop=True)

            if df_train_5m.empty or df_test_5m.empty:
                continue

            df_train_proc = detector.process_1m_signals(df_train_1m, detector.process_5m_structure(df_train_5m))
            df_test_proc = detector.process_1m_signals(df_test_1m, detector.process_5m_structure(df_test_5m))

            best_tp1 = base_bt_kw.get('tp1_rr', TP1_RR)
            best_rr = base_bt_kw.get('default_rr', DEFAULT_RR)
            best_is_profit = -float('inf')
            best_is_trades = 0

            for tp1_val in tp1_grid:
                for rr_val in rr_grid:
                    bt_is = Backtester(**{**base_bt_kw, 'tp1_rr': tp1_val, 'default_rr': rr_val})
                    tr_is, _ = bt_is.run(df_train_proc)
                    pnl_is = bt_is.balance - bt_is.initial_capital
                    if pnl_is > best_is_profit:
                        best_is_profit = pnl_is
                        best_tp1 = tp1_val
                        best_rr = rr_val
                        best_is_trades = len(tr_is)

            bt_oos = Backtester(**{**base_bt_kw, 'tp1_rr': best_tp1, 'default_rr': best_rr})
            tr_oos, _ = bt_oos.run(df_test_proc)
            oos_profit = bt_oos.balance - bt_oos.initial_capital

            is_profits.append(best_is_profit)
            oos_profits.append(oos_profit)
            folds.append({
                'fold': fold + 1,
                'is_start': str(train_ts_start),
                'is_end': str(train_ts_end),
                'oos_start': str(test_ts_start),
                'oos_end': str(test_ts_end),
                'best_tp1_rr': best_tp1,
                'best_rr': best_rr,
                'is_profit': round(float(best_is_profit), 1),
                'oos_profit': round(float(oos_profit), 1),
                'is_trades': best_is_trades,
                'oos_trades': len(tr_oos),
            })

        avg_is = float(np.mean(is_profits)) if is_profits else 0.0
        avg_oos = float(np.mean(oos_profits)) if oos_profits else 0.0
        wfe = (avg_oos / avg_is) * 100.0 if avg_is > 0 else (100.0 if avg_oos > 0 else 0.0)
        passed = bool(folds) and wfe >= 50.0 and avg_oos > 0.0

        return {
            'avg_is_profit': round(avg_is, 1),
            'avg_oos_profit': round(avg_oos, 1),
            'wfe': round(wfe, 2),
            'passed': bool(passed),
            'folds': folds,
        }
