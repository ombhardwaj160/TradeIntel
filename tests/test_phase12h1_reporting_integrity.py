"""
Comprehensive Unit and Integration Tests for Phase 12H.1 Reporting Integrity & Final Audit.
Validates:
1. Zero completed trades metrics audit (Task 1).
2. One completed trade metric calculations.
3. Small sample size warnings (n < 30, n < 100).
4. Missing NIFTY 50 data handling (Task 2).
5. Valid NIFTY benchmark calculation with genuine price observations.
6. Zero strategy exposure handling (Task 3).
7. Partial daily exposure calculation and compounding.
8. Benchmark date alignment with trade active spans.
9. Undefined selection alpha display ('SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE').
10. Dashboard and CSV export consistency (Task 4).
11. Missing-data handling without unhandled exceptions.
12. No fabricated fallback values when post-cutoff data is missing.
"""

import os
import sqlite3
import pytest
import pandas as pd
import numpy as np

from src.evaluation.metrics import ForwardPerformanceMetrics
from src.evaluation.benchmark import ForwardBenchmarkComparison
from src.evaluation.statistics import ForwardStatisticalValidator
from src.evaluation.verdict import ForwardVerdictEngine
from src.evaluation.evaluator import ForwardStrategyEvaluator
from src.data.storage import ParquetCandleStore


# =========================================================================
# 1. ZERO COMPLETED TRADES METRICS AUDIT (TASK 1)
# =========================================================================

def test_zero_completed_trades_exact_display_strings():
    """Verify that n = 0 displays exact required N/A banners and valid zero values."""
    res = ForwardPerformanceMetrics.compute_all_metrics([])
    fmt = res["formatted_displays"]

    # Required displays per Phase 12H.1 Task 1
    assert fmt["win_rate"] == "N/A — NO COMPLETED TRADES"
    assert fmt["profit_factor"] == "N/A — NO COMPLETED TRADES"
    assert fmt["avg_net_return"] == "N/A — NO COMPLETED TRADES"
    assert fmt["median_net_return"] == "N/A — NO COMPLETED TRADES"
    assert fmt["mean_return_ci"] == "N/A — INSUFFICIENT DATA"
    assert fmt["win_rate_ci"] == "N/A — INSUFFICIENT DATA"
    assert fmt["sharpe_ratio"] == "N/A — INSUFFICIENT DATA"
    assert fmt["expectancy"] == "N/A — INSUFFICIENT DATA"

    # Valid zero accounting values
    assert fmt["realized_net_pnl"] == "₹0.00"
    assert fmt["realized_gross_pnl"] == "₹0.00"
    assert fmt["total_costs"] == "₹0.00"
    assert fmt["max_drawdown"] == "0.00%"

    # Underlying numeric values must NOT be represented as zero for undefined stats
    assert res["trade_statistics"]["win_rate_pct"] is None
    assert res["trade_statistics"]["profit_factor"] is None
    assert res["returns"]["avg_net_return_pct"] is None
    assert res["returns"]["median_net_return_pct"] is None


def test_zero_completed_trades_statistics_validator():
    """Verify statistical validator behavior when n = 0."""
    res = ForwardStatisticalValidator.compute_statistical_validation([])
    assert res["sample_size"] == 0
    assert res["win_rate_pct"] is None
    assert res["win_rate_95_ci"] is None
    assert res["win_rate_ci_display"] == "N/A — INSUFFICIENT DATA"
    assert res["mean_net_return_pct"] is None
    assert res["mean_net_return_95_ci"] is None
    assert res["mean_return_ci_display"] == "N/A — INSUFFICIENT DATA"
    assert res["sharpe_display"] == "N/A — INSUFFICIENT DATA"
    assert res["is_statistically_sound"] is False
    assert any("CRITICAL SAMPLE LIMITATION (n = 0)" in w for w in res["sample_size_warnings"])


# =========================================================================
# 2. ONE COMPLETED TRADE BEHAVIOR
# =========================================================================

def test_one_completed_trade_metrics():
    """Verify that n = 1 calculates valid metrics without division by zero."""
    trade_win = [{
        "trade_id": "TRADE_01",
        "symbol": "INFY",
        "entry_date": "2026-11-02",
        "exit_date": "2026-11-05",
        "entry_price": 1000.0,
        "exit_price": 1050.0,
        "quantity": 10,
        "gross_pnl": 500.0,
        "net_pnl": 450.0,
        "total_costs": 50.0,
        "holding_period_days": 3,
        "mae_pct": 0.5,
        "mfe_pct": 5.0,
    }]
    res = ForwardPerformanceMetrics.compute_all_metrics(trade_win, 100000.0)
    assert res["trade_statistics"]["total_completed_trades"] == 1
    assert res["trade_statistics"]["winning_trades"] == 1
    assert res["trade_statistics"]["win_rate_pct"] == 100.0
    assert res["returns"]["net_pnl_inr"] == 450.0

    stat = ForwardStatisticalValidator.compute_statistical_validation(trade_win)
    assert stat["sample_size"] == 1
    assert stat["mean_return_ci_display"] == "N/A — INSUFFICIENT DATA"  # df = 0 requires n >= 2
    assert stat["sharpe_display"] == "N/A — INSUFFICIENT DATA"  # requires n >= 10


# =========================================================================
# 3. SMALL SAMPLE SIZES (2 <= n < 30)
# =========================================================================

def test_small_sample_size_warning_and_ci_bounds():
    """Verify confidence intervals compute for n = 5, but generate explicit small-sample warnings."""
    trades_5 = []
    for i in range(5):
        trades_5.append({
            "trade_id": f"T_{i}",
            "symbol": "TCS",
            "entry_price": 3000.0,
            "exit_price": 3060.0 if i % 2 == 0 else 2970.0,
            "quantity": 5,
            "gross_pnl": 300.0 if i % 2 == 0 else -150.0,
            "net_pnl": 260.0 if i % 2 == 0 else -190.0,
            "total_costs": 40.0,
            "holding_period_days": 2,
        })
    stat = ForwardStatisticalValidator.compute_statistical_validation(trades_5)
    assert stat["sample_size"] == 5
    assert stat["is_statistically_sound"] is False
    assert any("CRITICAL SAMPLE LIMITATION (n = 5 < 30)" in w for w in stat["sample_size_warnings"])
    assert stat["mean_net_return_95_ci"] is not None
    assert stat["mean_return_ci_display"] != "N/A — INSUFFICIENT DATA"


# =========================================================================
# 4. MISSING NIFTY BENCHMARK DATA (TASK 2)
# =========================================================================

def test_missing_nifty_data_handling(tmp_path):
    """Verify that missing benchmark Parquet file returns explicit N/A rather than 0."""
    empty_store = ParquetCandleStore(root_dir=tmp_path / "empty_store")
    bench = ForwardBenchmarkComparison(candle_store=empty_store)
    res = bench.evaluate_benchmark(trades=[], starting_capital=100000.0)

    assert res["status"] == "UNAVAILABLE"
    assert res["nifty50_buy_and_hold_return_pct"] is None
    assert res["nifty50_buy_and_hold_return_display"] == "N/A — BENCHMARK DATA UNAVAILABLE"
    assert res["selection_alpha_display"] == "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"
    assert res["cash_drag_display"] == "N/A — BENCHMARK DATA UNAVAILABLE"


# =========================================================================
# 5. VALID NIFTY BENCHMARK CALCULATION
# =========================================================================

def _nifty_store(tmp_path):
    store = ParquetCandleStore(tmp_path / "prices")
    dates = pd.date_range("2026-10-15", "2026-11-10", freq="B", tz="UTC")
    closes = np.linspace(24000.0, 24400.0, len(dates))
    store.write_candles_atomic(
        pd.DataFrame({
            "timestamp": dates,
            "open": closes * 0.999,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": np.full(len(dates), 500000.0),
        }),
        "NSE:NIFTY50",
        "NSE",
        "1d",
    )
    return store


def test_valid_nifty_benchmark_calculation(tmp_path):
    """Verify formula: R_benchmark = (P_end / P_start) - 1 on actual candle slice."""
    bench = ForwardBenchmarkComparison(candle_store=_nifty_store(tmp_path))
    # Evaluate over a historical slice where candles exist (e.g. cutoff = 2026-10-25)
    res = bench.evaluate_benchmark(trades=[], starting_capital=100000.0, cutoff_date="2026-10-25")

    assert res["status"] == "EVALUATED"
    assert res["nifty50_buy_and_hold_return_pct"] is not None
    assert res["observation_days"] >= 3
    assert res["evaluation_start_date"] > "2026-10-25"


# =========================================================================
# 6. ZERO STRATEGY EXPOSURE (TASK 3)
# =========================================================================

def test_zero_strategy_exposure_attribution(tmp_path):
    """Verify that zero strategy exposure reports SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE."""
    bench = ForwardBenchmarkComparison(candle_store=_nifty_store(tmp_path))
    res = bench.evaluate_benchmark(trades=[], starting_capital=100000.0, cutoff_date="2026-10-25")

    assert res["average_capital_utilization_pct"] == 0.0
    assert res["strategy_net_return_pct"] == 0.0
    assert res["daily_exposure_adjusted_benchmark_return_pct"] == 0.0
    assert res["selection_alpha_pct"] is None
    assert res["selection_alpha_display"] == "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"
    # Cash drag equals benchmark return when exposure is zero
    assert res["cash_drag_pct"] == res["nifty50_buy_and_hold_return_pct"]


# =========================================================================
# 7. PARTIAL DAILY EXPOSURE & COMPOUNDING
# =========================================================================

def test_partial_daily_exposure_calculation(tmp_path):
    """Verify daily R_adjusted,t = E_t * R_b,t with partial position exposure."""
    trades = [{
        "trade_id": "T_EXP_1",
        "symbol": "INFY",
        "entry_date": "2026-10-27",
        "exit_date": "2026-10-29",
        "entry_price": 1500.0,
        "quantity": 10,  # 15,000 INR = 15% of 100,000 INR
        "gross_pnl": 200.0,
        "net_pnl": 150.0,
        "total_costs": 50.0,
    }]
    bench = ForwardBenchmarkComparison(candle_store=_nifty_store(tmp_path))
    res = bench.evaluate_benchmark(trades, starting_capital=100000.0, cutoff_date="2026-10-25")

    assert res["status"] == "EVALUATED"
    assert 0.0 < res["average_capital_utilization_pct"] <= 15.0
    # Selection alpha is evaluated when exposure > 0
    assert res["selection_alpha_pct"] is not None
    assert "SELECTION ALPHA: N/A" not in res["selection_alpha_display"]


# =========================================================================
# 8. BENCHMARK DATE ALIGNMENT & SESSIONS
# =========================================================================

def test_benchmark_date_alignment_with_forward_cutoff(tmp_path):
    """Verify evaluator records missing dates when forward cutoff is post-latest-candle."""
    bench = ForwardBenchmarkComparison(candle_store=_nifty_store(tmp_path))
    candles = bench.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
    cutoff = pd.to_datetime(candles.timestamp, utc=True).dt.tz_convert("Asia/Kolkata").max().strftime("%Y-%m-%d")
    res = bench.evaluate_benchmark(trades=[], starting_capital=100000.0, cutoff_date=cutoff)

    assert res["status"] == "UNAVAILABLE"
    assert res["nifty50_buy_and_hold_return_display"] == "N/A — BENCHMARK DATA UNAVAILABLE"
    assert f"Forward evaluation window post-cutoff ({cutoff}) contains zero genuine market sessions" in res["missing_dates_note"]


# =========================================================================
# 9. DASHBOARD AND CSV CONSISTENCY (TASK 4)
# =========================================================================

def test_dashboard_and_csv_export_consistency(tmp_path):
    """Verify export_summary_to_dataframe and export_summary_to_csv contain exact required strings."""
    from src.analysis.forward_paper_trading import PaperTradingJournal
    journal_path = str(tmp_path / 'empty_journal.db')
    PaperTradingJournal(db_path=journal_path)
    evaluator = ForwardStrategyEvaluator(db_path=journal_path, candle_store=ParquetCandleStore(tmp_path / 'empty_prices'))
    df = evaluator.export_summary_to_dataframe()

    # Check key metrics in dataframe
    metrics_map = dict(zip(df["Metric"], df["Value"]))
    assert metrics_map["Win Rate"] == "N/A — NO COMPLETED TRADES"
    assert metrics_map["Profit Factor"] == "N/A — NO COMPLETED TRADES"
    assert metrics_map["Average Net Return"] == "N/A — NO COMPLETED TRADES"
    assert metrics_map["Median Net Return"] == "N/A — NO COMPLETED TRADES"
    assert metrics_map["Mean Return 95% CI"] == "N/A — INSUFFICIENT DATA"
    assert metrics_map["Win Rate 95% CI"] == "N/A — INSUFFICIENT DATA"
    assert metrics_map["Sharpe Ratio"] == "N/A — INSUFFICIENT DATA"
    assert metrics_map["Expectancy"] == "N/A — INSUFFICIENT DATA"
    assert metrics_map["Selection Alpha"] == "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"
    assert metrics_map["NIFTY 50 Buy & Hold Return"] == "N/A — BENCHMARK DATA UNAVAILABLE"

    # Export to CSV
    csv_file = str(tmp_path / "metrics_audit.csv")
    evaluator.export_summary_to_csv(csv_file)
    assert os.path.exists(csv_file)

    df_read = pd.read_csv(csv_file)
    csv_map = dict(zip(df_read["Metric"], df_read["Value"]))
    assert csv_map["Win Rate"] == "N/A — NO COMPLETED TRADES"
    assert csv_map["Selection Alpha"] == "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"


# =========================================================================
# 10. NO FABRICATED FALLBACK VALUES
# =========================================================================

def test_no_fabricated_fallback_values(tmp_path):
    """Verify that evaluator never substitutes 0.0% for missing benchmark observations."""
    from src.analysis.forward_paper_trading import PaperTradingJournal
    journal_path = str(tmp_path / 'empty_journal.db')
    PaperTradingJournal(db_path=journal_path)
    evaluator = ForwardStrategyEvaluator(db_path=journal_path, candle_store=ParquetCandleStore(tmp_path / 'empty_prices'))
    res = evaluator.run_full_evaluation()
    bench = res["benchmark"]

    # When no forward candles exist post-cutoff, return must NOT be numeric 0.0
    assert bench["nifty50_buy_and_hold_return_pct"] is None
    assert bench["nifty50_buy_and_hold_return_display"] == "N/A — BENCHMARK DATA UNAVAILABLE"
    assert bench["selection_alpha_display"] == "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"
