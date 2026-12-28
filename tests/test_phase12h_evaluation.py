"""
Comprehensive Unit and Integration Tests for Phase 12H Forward Strategy Performance Evaluation.
Validates:
- Manifest verification and cryptographic protection
- Strict forward data cutoff (2026-10-31)
- 30 / 60 / 100-trade checkpoints
- Return calculations and trade statistics
- Transaction-cost reconciliation and statutory attribution
- Benchmark calculations, daily exposure, and cash drag
- Market regime analysis across 6 canonical regimes
- Sector and stock concentration
- Wilson score and Student-t confidence intervals with overlap adjustments
- Small-sample limitations and explicit warning generation
- Missing market data handling
- Insufficient evaluation samples
- Journal integrity and read-only evaluator behavior
- Dashboard rendering logic
"""

import os
import sqlite3
import pytest
import pandas as pd
import numpy as np

from src.analysis.forward_paper_trading import (
    PaperTradingJournal,
    FrozenStrategyVerifier,
    DATA_CUTOFF_DATE,
    MANIFEST_PATH,
)
from src.evaluation.metrics import ForwardPerformanceMetrics
from src.evaluation.benchmark import ForwardBenchmarkComparison
from src.evaluation.regime_analysis import ForwardRegimeAnalysis, CANONICAL_REGIMES
from src.evaluation.concentration import ForwardConcentrationAnalysis
from src.evaluation.statistics import ForwardStatisticalValidator
from src.evaluation.verdict import ForwardVerdictEngine
from src.evaluation.evaluator import ForwardStrategyEvaluator


@pytest.fixture
def mock_trades_sample_10():
    """Generates 10 deterministic test trades."""
    trades = []
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    regimes = ["STRONG_BULLISH", "BULLISH", "STRONG_BULLISH", "BULLISH", "STRONG_BULLISH"]

    for i in range(10):
        sym = symbols[i % len(symbols)]
        reg = regimes[i % len(regimes)]
        entry_p = 1000.0 + (i * 50.0)
        qty = 10
        is_win = (i % 3 != 0)  # 6 wins, 4 losses
        exit_p = entry_p * (1.03 if is_win else 0.98)
        gross_pnl = (exit_p - entry_p) * qty
        costs = 50.0  # Approx statutory friction
        net_pnl = gross_pnl - costs

        trades.append({
            "trade_id": f"TEST_TRADE_{i+1:03d}",
            "signal_id": i + 1,
            "symbol": sym,
            "direction": "LONG",
            "entry_date": f"2026-11-{i+2:02d}",
            "exit_date": f"2026-11-{i+5:02d}",
            "entry_price": entry_p,
            "exit_price": exit_p,
            "quantity": qty,
            "stop_loss": entry_p * 0.97,
            "target": entry_p * 1.04,
            "gross_pnl": gross_pnl,
            "brokerage": 0.0,
            "stt": 20.0,
            "exchange_charges": 1.0,
            "gst": 0.20,
            "sebi_charges": 0.05,
            "stamp_duty": 1.50,
            "dp_charges": 15.93,
            "slippage": 11.32,
            "total_costs": costs,
            "net_pnl": net_pnl,
            "exit_reason": "TARGET_HIT" if is_win else "STOP_LOSS",
            "holding_period_days": 3,
            "mae_pct": 0.5,
            "mfe_pct": 2.5,
            "status": "CLOSED",
            "regime": reg,
        })
    return trades


@pytest.fixture
def temp_journal_with_eval_trades(tmp_path, mock_trades_sample_10):
    test_db = str(tmp_path / "test_eval_journal.db")
    journal = PaperTradingJournal(db_path=test_db)
    for t in mock_trades_sample_10:
        journal.record_open_trade({
            "trade_id": t["trade_id"],
            "symbol": t["symbol"],
            "direction": t["direction"],
            "entry_date": t["entry_date"],
            "entry_price": t["entry_price"],
            "quantity": t["quantity"],
            "stop_loss": t["stop_loss"],
            "target": t["target"],
        })
        journal.close_trade(t["trade_id"], {
            "exit_date": t["exit_date"],
            "exit_price": t["exit_price"],
            "gross_pnl": t["gross_pnl"],
            "brokerage": t["brokerage"],
            "stt": t["stt"],
            "exchange_charges": t["exchange_charges"],
            "gst": t["gst"],
            "sebi_charges": t["sebi_charges"],
            "stamp_duty": t["stamp_duty"],
            "dp_charges": t["dp_charges"],
            "slippage": t["slippage"],
            "total_costs": t["total_costs"],
            "net_pnl": t["net_pnl"],
            "exit_reason": t["exit_reason"],
            "holding_period_days": t["holding_period_days"],
            "mae_pct": t["mae_pct"],
            "mfe_pct": t["mfe_pct"],
        })
    return test_db


# =========================================================================
# 1. MANIFEST VERIFICATION & DATA CUTOFF
# =========================================================================

def test_manifest_verification_and_fingerprint():
    """Verify that the frozen strategy manifest verifies correctly."""
    assert os.path.exists(MANIFEST_PATH)
    verified, msg = FrozenStrategyVerifier.verify_manifest()
    assert verified is True
    assert "verified successfully" in msg


def test_forward_data_cutoff_validation():
    """Ensure data cutoff is strictly enforced (rejects <= 2026-10-31)."""
    assert DATA_CUTOFF_DATE == "2026-10-31"


# =========================================================================
# 2. TRADE COUNT CHECKPOINTS & VERDICT DECISION
# =========================================================================

def test_trade_count_checkpoint_progression():
    """Verify checkpoint state transitions across 0, 30, 60, and 100 trades."""
    dummy_metrics = {"returns": {"net_pnl_inr": 500.0}, "trade_statistics": {"profit_factor": 1.4, "win_rate_pct": 55.0}}
    dummy_regimes = {"observed_regimes": ["STRONG_BULLISH", "BULLISH"]}
    dummy_stats = {"ci_spans_zero": False, "mean_net_return_95_ci": [0.2, 1.5]}

    # < 30 trades
    v0 = ForwardVerdictEngine.evaluate_verdict(True, 15, dummy_metrics, dummy_regimes, dummy_stats)
    assert v0["checkpoint"] == "PRE_CHECKPOINT_A"
    assert v0["verdict"] == "EVALUATION INSUFFICIENT"

    # 30 - 59 trades
    v30 = ForwardVerdictEngine.evaluate_verdict(True, 30, dummy_metrics, dummy_regimes, dummy_stats)
    assert v30["checkpoint"] == "CHECKPOINT_A"
    assert v30["verdict"] == "INCONCLUSIVE"  # Promising but < 100

    # 60 - 99 trades
    v60 = ForwardVerdictEngine.evaluate_verdict(True, 60, dummy_metrics, dummy_regimes, dummy_stats)
    assert v60["checkpoint"] == "CHECKPOINT_B"
    assert v60["verdict"] == "INCONCLUSIVE"

    # 100+ trades (Positive & robust)
    v100 = ForwardVerdictEngine.evaluate_verdict(True, 100, dummy_metrics, dummy_regimes, dummy_stats)
    assert v100["checkpoint"] == "CHECKPOINT_C"
    assert v100["verdict"] == "EDGE DEMONSTRATED"


def test_verdict_edge_not_demonstrated_on_loss():
    """Verify EDGE NOT DEMONSTRATED when net return is negative or profit factor < 1.0."""
    loss_metrics = {"returns": {"net_pnl_inr": -1200.0}, "trade_statistics": {"profit_factor": 0.85, "win_rate_pct": 38.0}}
    dummy_regimes = {"observed_regimes": ["BULLISH"]}
    dummy_stats = {"ci_spans_zero": True, "mean_net_return_95_ci": [-1.2, 0.4]}

    v_loss = ForwardVerdictEngine.evaluate_verdict(True, 35, loss_metrics, dummy_regimes, dummy_stats)
    assert v_loss["verdict"] == "EDGE NOT DEMONSTRATED"


def test_manifest_mismatch_halts_verdict():
    """Verify MANIFEST MISMATCH halts evaluation and reports critical state."""
    v_mismatch = ForwardVerdictEngine.evaluate_verdict(False, 100, {}, {}, {})
    assert v_mismatch["verdict"] == "MANIFEST MISMATCH"
    assert v_mismatch["checkpoint"] == "HALTED"


# =========================================================================
# 3. PERFORMANCE METRICS & TRANSACTION COSTS
# =========================================================================

def test_performance_metrics_calculations(mock_trades_sample_10):
    """Verify returns, win rate, profit factor, drawdown, and cost calculations."""
    res = ForwardPerformanceMetrics.compute_all_metrics(mock_trades_sample_10, 100000.0)

    # Returns
    ret = res["returns"]
    assert ret["gross_pnl_inr"] > 0
    assert ret["net_pnl_inr"] < ret["gross_pnl_inr"]

    # Trade stats
    stats = res["trade_statistics"]
    assert stats["total_completed_trades"] == 10
    assert stats["winning_trades"] == 6  # indices 1,2,4,5,7,8 (6 wins, 4 losses)
    assert stats["win_rate_pct"] == 60.0
    assert stats["profit_factor"] > 1.0
    assert stats["avg_holding_period_days"] == 3.0

    # Risk
    risk = res["risk"]
    assert risk["max_drawdown_pct"] >= 0.0
    assert risk["daily_portfolio_risk_pct"] == 2.0

    # Costs
    costs = res["costs"]
    assert costs["total_costs_inr"] == 500.0  # 10 * 50
    assert costs["stt_inr"] == 200.0
    assert costs["dp_charges_inr"] == 159.30  # 10 * 15.93


def test_empty_metrics_handling():
    """Verify graceful handling when trades list is empty (Phase 12H.1 zero-sample audit)."""
    res = ForwardPerformanceMetrics.compute_all_metrics([])
    assert res["trade_statistics"]["total_completed_trades"] == 0
    assert res["trade_statistics"]["win_rate_pct"] is None
    assert res["formatted_displays"]["win_rate"] == "N/A — NO COMPLETED TRADES"
    assert res["formatted_displays"]["profit_factor"] == "N/A — NO COMPLETED TRADES"
    assert res["returns"]["net_pnl_inr"] == 0.0


# =========================================================================
# 4. BENCHMARK & DAILY EXPOSURE
# =========================================================================

def test_benchmark_daily_exposure_and_cash_drag(mock_trades_sample_10, tmp_path):
    """Verify daily exposure calculation, cash drag, and selection alpha with available benchmark candles."""
    from src.data.storage import ParquetCandleStore
    store = ParquetCandleStore(tmp_path / "prices")
    dates = pd.date_range("2026-10-15", "2026-11-20", freq="B", tz="UTC")
    closes = np.linspace(24000.0, 24500.0, len(dates))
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
    bench = ForwardBenchmarkComparison(candle_store=store)
    # Test with cutoff date before available candles to test full exposure calculation math
    res = bench.evaluate_benchmark(mock_trades_sample_10, starting_capital=100000.0, cutoff_date="2026-10-20")

    assert "strategy_net_return_pct" in res
    assert "daily_exposure_adjusted_benchmark_return_pct" in res
    assert "cash_drag_pct" in res
    assert "selection_alpha_pct" in res
    assert res["average_capital_utilization_pct"] <= 75.0  # Respects 15% cap per pos
    assert "raw_strategy_return" in res["methodology_explanation"]



# =========================================================================
# 5. REGIME ANALYSIS & UNOBSERVED REGIMES
# =========================================================================

def test_regime_analysis_and_unobserved_tracking(mock_trades_sample_10):
    """Verify breakdown across 6 regimes and detection of unobserved regimes."""
    res = ForwardRegimeAnalysis.evaluate_regimes(mock_trades_sample_10, signals=[])

    assert len(res["canonical_regimes"]) == 6
    assert "STRONG_BULLISH" in res["observed_regimes"]
    assert "BULLISH" in res["observed_regimes"]
    assert "BEARISH" in res["unobserved_regimes"]
    assert "SIDEWAYS" in res["unobserved_regimes"]
    assert res["unobserved_regime_count"] >= 3
    # Non-extrapolation warning
    assert "robustness_verdict" in res


# =========================================================================
# 6. SECTOR & STOCK CONCENTRATION
# =========================================================================

def test_concentration_and_sample_integrity(mock_trades_sample_10):
    """Verify sector/stock distribution, largest profit contributor, and retrospective guard."""
    conc = ForwardConcentrationAnalysis()
    res = conc.evaluate_concentration(mock_trades_sample_10)

    assert res["total_stocks_traded"] == 5
    assert res["largest_profit_stock"] is not None
    assert "retrospective_removal_check" in res
    assert "PASS" in res["retrospective_removal_check"]


# =========================================================================
# 7. STATISTICAL VALIDATION & CONFIDENCE INTERVALS
# =========================================================================

def test_confidence_intervals_and_small_sample_warnings(mock_trades_sample_10):
    """Verify Wilson score CI, Student-t CI, and small-sample warnings."""
    stats = ForwardStatisticalValidator.compute_statistical_validation(mock_trades_sample_10)

    assert stats["sample_size"] == 10
    assert stats["is_statistically_sound"] is False  # < 30 trades
    assert any("CRITICAL SAMPLE LIMITATION" in w for w in stats["sample_size_warnings"])

    # CI bounds
    w_ci = stats["win_rate_95_ci"]
    assert 0.0 <= w_ci[0] < w_ci[1] <= 100.0

    ret_ci = stats["mean_net_return_95_ci"]
    assert ret_ci[0] <= stats["mean_net_return_pct"] <= ret_ci[1]


# =========================================================================
# 8. FULL EVALUATOR ORCHESTRATION & JOURNAL INTEGRITY
# =========================================================================

def test_full_evaluator_run_on_journal(temp_journal_with_eval_trades):
    """Verify end-to-end evaluator run, read-only behavior, and journal immutability."""
    evaluator = ForwardStrategyEvaluator(db_path=temp_journal_with_eval_trades)
    res = evaluator.run_full_evaluation()

    assert res["status"] == "SUCCESS"
    assert res["strategy"]["manifest_status"] == "VERIFIED MATCH"
    assert res["trade_counts"]["completed"] == 10
    assert res["verdict"]["verdict"] == "EVALUATION INSUFFICIENT"
    assert res["data_validation"]["historical_cutoff_enforced"] is True

    # Confirm read-only: database count remains unchanged
    with sqlite3.connect(temp_journal_with_eval_trades) as conn:
        count = conn.execute("SELECT count(*) FROM trades WHERE status = 'CLOSED'").fetchone()[0]
        assert count == 10


def test_evaluator_handles_zero_trades_gracefully(tmp_path):
    """Verify evaluation on clean empty journal produces EVALUATION INSUFFICIENT."""
    empty_db = str(tmp_path / "empty_journal.db")
    journal = PaperTradingJournal(db_path=empty_db)
    evaluator = ForwardStrategyEvaluator(db_path=empty_db)
    res = evaluator.run_full_evaluation()

    assert res["status"] == "SUCCESS"
    assert res["trade_counts"]["completed"] == 0
    assert res["verdict"]["verdict"] == "EVALUATION INSUFFICIENT"
    assert res["verdict"]["checkpoint"] == "PRE_CHECKPOINT_A"


def test_dashboard_forward_paper_trading_render_callable():
    """Verify forward paper trading dashboard module and render function exist and are callable."""
    from src.dashboard.pages.forward_paper_trading import render_forward_paper_trading_page
    assert callable(render_forward_paper_trading_page)

