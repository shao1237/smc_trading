import os
import argparse
import pandas as pd
import smc_trader.config as _cfg
from smc_trader.config import (
    SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, SHIOAJI_SIMULATION, INITIAL_CAPITAL, DEFAULT_RR,
    SWING_WINDOW_5M, SWING_WINDOW_1M, VOLUME_MA_PERIOD, VOLUME_MULT, MAX_SL_POINTS, ATR_MULT
)
from smc_trader.data_provider import ShioajiDataProvider, MockDataProvider, resample_to_5m
from smc_trader.smc_detector import SMCDetector
from smc_trader.backtester import Backtester
from smc_trader.reporter import Reporter
from smc_trader.stats_validator import StatsValidator

TP1_RR = getattr(_cfg, "TP1_RR", 2.0)
MAX_PENDING_BARS = getattr(_cfg, "MAX_PENDING_BARS", 20)
MIN_SL_POINTS = getattr(_cfg, "MIN_SL_POINTS", 20.0)
MIN_SIGNAL_LEVEL = getattr(_cfg, "MIN_SIGNAL_LEVEL", 2)
DEFAULT_TIME_FILTER = getattr(_cfg, "DEFAULT_TIME_FILTER", True)
DEFAULT_ENTRY_MODE = getattr(_cfg, "DEFAULT_ENTRY_MODE", "limit")
DEFAULT_SL_MODE = getattr(_cfg, "DEFAULT_SL_MODE", "two_stage")
DEFAULT_TP_MODE = getattr(_cfg, "DEFAULT_TP_MODE", "single")
DEFAULT_ISQ_MODE = getattr(_cfg, "DEFAULT_ISQ_MODE", False)
DEFAULT_ADD_ON_MODE = getattr(_cfg, "DEFAULT_ADD_ON_MODE", False)

def main():
    parser = argparse.ArgumentParser(description="SMC+SNR 台指期自動化交易回測系統")
    parser.add_argument("--mode", type=str, choices=["mock", "shioaji"], default="mock",
                        help="資料來源模式: mock (模擬數據) 或 shioaji (永豐金 API)")
    parser.add_argument("--start", type=str, default="2026-06-25",
                        help="回測開始日期 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2026-07-02",
                        help="回測結束日期 (YYYY-MM-DD)")
    parser.add_argument("--rr", type=float, default=DEFAULT_RR,
                        help="風險報酬比 (Risk-Reward Ratio)")
    parser.add_argument("--tp1-rr", type=float, default=TP1_RR,
                        help="第一階段停利風險報酬比 (TP1 R:R)")
    parser.add_argument("--entry-mode", type=str, choices=["limit", "market"], default=DEFAULT_ENTRY_MODE,
                        help="進場執行模式: limit (限價回踩) 或 market (市價追價)")
    parser.add_argument("--sl-mode", type=str, choices=["single", "two_stage"], default=DEFAULT_SL_MODE,
                        help="止損模式: single (單一止損) 或 two_stage (兩階段止損)")
    parser.add_argument("--tp-mode", type=str, choices=["single", "two_stage"], default=DEFAULT_TP_MODE,
                        help="停利模式: single (單一目標) 或 two_stage (兩階段停利)")
    parser.add_argument("--min-signal-level", type=int, default=MIN_SIGNAL_LEVEL,
                        help="最低進場訊號星級 (1=Sweep, 2=MSS, 3=CISD)")
    parser.add_argument("--isq", dest="isq_mode", action="store_true", default=DEFAULT_ISQ_MODE,
                        help="啟用當沖強制平倉 (13:30-13:45)")
    parser.add_argument("--no-isq", dest="isq_mode", action="store_false",
                        help="停用當沖強制平倉 (允許留倉)")
    parser.add_argument("--add-on", dest="add_on_mode", action="store_true", default=DEFAULT_ADD_ON_MODE,
                        help="啟用同向加碼")
    parser.add_argument("--no-add-on", dest="add_on_mode", action="store_false",
                        help="停用同向加碼")
    parser.add_argument("--api-key", type=str, default=SHIOAJI_API_KEY,
                        help="Shioaji API Key")
    parser.add_argument("--secret-key", type=str, default=SHIOAJI_SECRET_KEY,
                        help="Shioaji Secret Key")
    parser.add_argument("--validate", action="store_true",
                        help="是否啟用蒙地卡羅/Bootstrap/WFA 等高階統計檢定")
    parser.add_argument("--num-tests", type=int, default=64,
                        help="Bonferroni 校正所測試的參數組數量")
    parser.add_argument("--vol-mult", type=float, default=VOLUME_MULT,
                        help="CISD 的成交量爆量判定倍數")
    parser.add_argument("--max-sl", type=float, default=MAX_SL_POINTS,
                        help="單筆交易最大虧損止損點數限制")
    parser.add_argument("--atr-mult", type=float, default=ATR_MULT,
                        help="ATR 波動率倍數門檻")
    
    args = parser.parse_args()

    print("=" * 60)
    print("           SMC + SNR 台指期交易策略自動化回測系統           ")
    print("=" * 60)
    print(f"運行模式: {args.mode.upper()}")
    print(f"時間區間: {args.start} 至 {args.end}")
    print(f"進場模式: {args.entry_mode} | TP1 R:R: {args.tp1_rr} | 風險報酬比 (R:R): {args.rr}")
    print("-" * 60)

    # 1. 取得數據
    df_1m = None
    if args.mode == "shioaji":
        # 檢查參數是否提供
        k = args.api_key
        s = args.secret_key
        if not k or not s:
            print("[警告] 未設定 Shioaji API_KEY 或 SECRET_KEY。將自動 Fallback 至 MOCK 模擬數據模式！")
            args.mode = "mock"
        else:
            try:
                provider = ShioajiDataProvider(
                    api_key=k,
                    secret_key=s,
                    simulation=SHIOAJI_SIMULATION
                )
                df_1m = provider.get_1m_data(start_date=args.start, end_date=args.end)
            except Exception as e:
                print(f"[錯誤] Shioaji 資料撈取失敗: {str(e)}")
                print("[提示] 將自動 Fallback 至 MOCK 模擬數據模式以利程式順利運行！")
                args.mode = "mock"

    if args.mode == "mock":
        provider = MockDataProvider()
        df_1m = provider.get_1m_data(start_date=args.start, end_date=args.end)

    if df_1m is None or df_1m.empty:
        print("[嚴重錯誤] 無法獲取 K 線數據，程式終止。")
        return

    print(f"成功加載 1M 原始數據: 共 {len(df_1m)} 根 K 線")

    # 2. 合成 5M K 線
    print("正在將 1M 資料合成為 5M 結構數據...")
    df_5m = resample_to_5m(df_1m)
    print(f"5M 數據合成完畢: 共 {len(df_5m)} 根 K 線")

    # 3. SMC & SNR 特徵辨識
    print("正在進行 SMC 核心結構與特徵檢測 (BOS, MSS, Sweep, FVG, OB, CISD)...")
    detector = SMCDetector(
        swing_window_5m=SWING_WINDOW_5M,
        swing_window_1m=SWING_WINDOW_1M,
        volume_ma_period=VOLUME_MA_PERIOD,
        volume_mult=args.vol_mult,
        atr_mult=args.atr_mult
    )
    
    # 3.1 處理 5M 大結構
    df_5m_processed = detector.process_5m_structure(df_5m)
    
    # 3.2 處理 1M 內部結構與信號標註
    df_1m_processed = detector.process_1m_signals(df_1m, df_5m_processed)
    print("特徵識別完成。")

    # 4. 執行回測
    print("開始執行逐 K 棒回測交易模擬...")
    bt_kwargs = {
        "initial_capital": INITIAL_CAPITAL,
        "default_rr": args.rr,
        "tp1_rr": args.tp1_rr,
        "max_pending_bars": MAX_PENDING_BARS,
        "min_sl_points": MIN_SL_POINTS,
        "max_sl_points": args.max_sl,
        "time_filter": DEFAULT_TIME_FILTER,
        "entry_mode": args.entry_mode,
        "sl_mode": args.sl_mode,
        "tp_mode": args.tp_mode,
        "isq_mode": args.isq_mode,
        "add_on_mode": args.add_on_mode,
        "min_signal_level": args.min_signal_level,
    }
    backtester = Backtester(**bt_kwargs)
    trades, df_backtested = backtester.run(df_1m_processed)
    print(f"回測執行完畢。總成交平倉腿數: {len(trades)} 筆")

    # 5. 生成報告與圖表
    print("正在計算策略指標與生成回測報告...")
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(output_dir, exist_ok=True)
    
    reporter = Reporter(output_dir=output_dir)
    
    # 5.1 執行高階統計檢定 (若啟用了 --validate)
    val_metrics = None
    val_img_path = None
    if args.validate:
        print("正在執行高階統計檢定 (MCPT, Bootstrap, WFA, Bonferroni)...")
        validator = StatsValidator(
            point_value=backtester.point_value,
            slippage=backtester.slippage,
            commission=backtester.commission,
        )
        
        # A. Bootstrap CI
        boot_res = validator.run_bootstrap_ci(trades, num_bootstrap=2000)
        
        # B. MCPT
        mcpt_res = validator.run_mcpt(trades, num_permutations=1000)
        
        # C. Bonferroni 校正
        bonf_res = validator.run_bonferroni(mcpt_res['p_value'], num_tests=args.num_tests)
        
        # D. Walk-Forward Analysis (使用真實 Backtester)
        wfa_res = validator.run_walk_forward(
            df_1m,
            df_5m,
            num_folds=3,
            backtester_kwargs=bt_kwargs,
            detector_kwargs={
                "swing_window_5m": SWING_WINDOW_5M,
                "swing_window_1m": SWING_WINDOW_1M,
                "volume_ma_period": VOLUME_MA_PERIOD,
                "volume_mult": args.vol_mult,
                "atr_mult": args.atr_mult,
            },
        )

        # E. 保守 OHLC 路徑下界檢查 (reverse_ohlc)
        bt_reverse = Backtester(**{**bt_kwargs, "intrabar_path": "reverse_ohlc"})
        bt_reverse.run(df_1m_processed)
        reverse_ohlc_pnl = round(float(bt_reverse.balance - bt_reverse.initial_capital), 2)
        
        val_metrics = {
            'mcpt': mcpt_res,
            'bootstrap': boot_res,
            'bonferroni': bonf_res,
            'wfa': wfa_res,
            'conservative_reverse_ohlc_pnl': reverse_ohlc_pnl,
        }
        
        # 繪製統計檢定直方圖
        val_img_path = reporter.plot_validation_charts(
            mcpt_dist=mcpt_res['distribution'],
            real_profit=mcpt_res['real_profit'],
            p_value=mcpt_res['p_value'],
            bootstrap_dist=boot_res['distribution'],
            low_ci=boot_res['low_ci'],
            high_ci=boot_res['high_ci'],
            filename="validation_charts.png"
        )
        print("高階統計檢定完成，並已生成檢定分佈圖表。")

    # 從 trades 重建 equity_curve
    equity_curve = [{'ts': df_1m_processed['ts'].iloc[0], 'equity': INITIAL_CAPITAL, 'balance': INITIAL_CAPITAL}]
    for t in trades:
        equity_curve.append({'ts': t['exit_time'], 'equity': t['balance_after'], 'balance': t['balance_after']})

    # 計算指標
    metrics = reporter.calculate_metrics(trades, equity_curve, INITIAL_CAPITAL)
    
    # 繪製曲線圖
    equity_img_path = reporter.plot_equity_curve(equity_curve, filename="equity_curve.png")
    
    # 生成 HTML
    report_html_path = reporter.generate_html_report(
        metrics, 
        trades, 
        equity_img_path, 
        validation_metrics=val_metrics, 
        validation_filepath=val_img_path, 
        filename="report.html"
    )

    # 6. 輸出摘要至終端機
    print("=" * 60)
    print("                       回測結果摘要                       ")
    print("=" * 60)
    print(f"初始資金 : {INITIAL_CAPITAL:,.0f} NTD")
    print(f"期末淨值 : {metrics['ending_equity']:,.0f} NTD")
    print(f"淨損益   : {metrics['net_profit']:+,.0f} NTD")
    print(f"總交易數 : {metrics['total_trades']} 筆母倉位 / {metrics.get('total_legs', metrics['total_trades'])} 筆平倉腿 (獲利: {metrics['total_wins']} 筆, 虧損: {metrics['total_losses']} 筆)")
    print(f"勝率     : {metrics['win_rate']}%")
    print(f"平均盈虧比 (R:R) : {metrics['avg_rr']}")
    print(f"獲利因子 (Profit Factor) : {metrics['profit_factor']}")
    print(f"最大回撤 (MDD)          : {metrics['max_drawdown_pct']}%")
    if val_metrics:
        print("-" * 60)
        print("                     高階統計驗證結果                     ")
        print("-" * 60)
        print(f"MCPT p-value       : {val_metrics['mcpt']['p_value']} (通過: {val_metrics['mcpt']['passed']})")
        print(f"Bonferroni 校正門檻 : {val_metrics['bonferroni']['adjusted_alpha']} (N={val_metrics['bonferroni']['num_tests']}, 通過: {val_metrics['bonferroni']['passed']})")
        print(f"Walk-Forward (WFE) : {val_metrics['wfa']['wfe']}% (通過: {val_metrics['wfa']['passed']})")
        print(f"Bootstrap 95% CI   : [{val_metrics['bootstrap']['low_ci']}, {val_metrics['bootstrap']['high_ci']}] (通過: {val_metrics['bootstrap']['passed']})")
        print(f"保守路徑 (reverse_ohlc) 淨損益 : {val_metrics['conservative_reverse_ohlc_pnl']:+,.0f} NTD")
    print("=" * 60)
    print(f"資產曲線圖已儲存至: [equity_curve.png](file:///{equity_img_path.replace(os.sep, '/')})")
    if val_img_path:
        print(f"高階統計圖已儲存至: [validation_charts.png](file:///{val_img_path.replace(os.sep, '/')})")
    print(f"HTML 互動報告已生成至: [report.html](file:///{report_html_path.replace(os.sep, '/')})")
    print("=" * 60)

if __name__ == "__main__":
    main()
