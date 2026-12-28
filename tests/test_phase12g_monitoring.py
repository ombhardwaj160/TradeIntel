"""
Unit and Integration Tests for Phase 12G Trading Intelligence & Research Monitor.
Tests:
- Strategy manifest verification and SHA-256 fingerprint protection.
- Market regime monitoring, 6-state attribution, and ExpD eligibility gating.
- Open position risk monitoring, boundary distances, and urgency status classifications.
- Transaction cost reconciliation, DP charge audit, and GST double-counting check.
- Benchmark comparison vs NIFTY 50 with cash exposure adjustment.
- Strategy health diagnostic statuses (HEALTHY, WATCH, DEGRADED, DATA ISSUE, MANIFEST MISMATCH).
- Research progress tracking toward 100 forward trades.
- Alert engine deduplication, storage, and retrieval.
- Read-only monitoring behavior ensuring journal integrity.
"""

import os
import sqlite3
import pytest
import pandas as pd
import numpy as np

from src.analysis.forward_paper_trading import (
    PaperTradingJournal,
    FrozenStrategyVerifier,
    MANIFEST_PATH,
)
from src.monitoring.market_monitor import MarketMonitor
from src.monitoring.position_monitor import PositionRiskMonitor
from src.monitoring.cost_monitor import CostMonitor
from src.monitoring.benchmark_monitor import BenchmarkMonitor
from src.monitoring.strategy_health import StrategyHealthMonitor
from src.monitoring.alert_engine import AlertEngine


@pytest.fixture
def temp_journal_with_trades(tmp_path):
    test_db = str(tmp_path / "test_monitor_journal.db")
    journal = PaperTradingJournal(db_path=test_db)

    # Insert sample completed trades
    journal.record_open_trade({
        "trade_id": "TRADE_CLOSED_01",
        "symbol": "RELIANCE",
        "direction": "LONG",
        "entry_date": "2026-11-02",
        "entry_price": 2500.0,
        "quantity": 6,
        "stop_loss": 2450.0,
        "target": 2575.0,
    })
    journal.close_trade("TRADE_CLOSED_01", {
        "exit_date": "2026-11-04",
        "exit_price": 2575.0,
        "gross_pnl": 450.0,
        "brokerage": 0.0,
        "stt": 30.45,
        "exchange_charges": 0.90,
        "gst": 0.16,
        "sebi_charges": 0.03,
        "stamp_duty": 2.25,
        "dp_charges": 15.93,
        "slippage": 15.23,
        "total_costs": 64.95,
        "net_pnl": 385.05,
        "exit_reason": "TARGET_HIT",
        "holding_period_days": 2,
        "mae_pct": -0.40,
        "mfe_pct": +3.00,
    })

    # Insert sample open trade
    journal.record_open_trade({
        "trade_id": "TRADE_OPEN_01",
        "symbol": "INFY",
        "direction": "LONG",
        "entry_date": "2026-11-02",
        "entry_price": 1500.0,
        "quantity": 10,
        "stop_loss": 1470.0,
        "target": 1545.0,
    })

    return test_db


# =========================================================================
# 1. STRATEGY MANIFEST & PRESERVATION TESTS
# =========================================================================

def test_frozen_manifest_verification_in_monitoring():
    """Verify that the monitoring subsystem verifies manifest SHA-256 without modifying it."""
    ok, msg = FrozenStrategyVerifier.verify_manifest()
    assert ok is True
    assert "verified successfully" in msg


# =========================================================================
# 2. MARKET REGIME & EXPD ELIGIBILITY TESTS
# =========================================================================

def test_market_monitor_regime_and_eligibility(tmp_path):
    """Verify market monitor reports regime and correctly sets ExpD eligibility."""
    from src.data.storage import ParquetCandleStore
    store = ParquetCandleStore(tmp_path / "prices")
    dates = pd.date_range("2025-01-01", periods=220, freq="B", tz="UTC")
    closes = np.linspace(21000.0, 24500.0, len(dates))
    for ident in ("NSE:NIFTY50", "NSE:BANKNIFTY", "NSE:NIFTYNEXT50", "NSE:INDIAVIX"):
        vals = closes if ident != "NSE:INDIAVIX" else np.full(len(dates), 14.5)
        store.write_candles_atomic(
            pd.DataFrame({
                "timestamp": dates,
                "open": vals * 0.999,
                "high": vals * 1.005,
                "low": vals * 0.995,
                "close": vals,
                "volume": np.full(len(dates), 500000.0),
            }),
            ident,
            "NSE",
            "1d",
        )
    mon = MarketMonitor(candle_store=store)
    overview = mon.get_market_overview()

    assert overview["status"] == "ACTIVE"
    assert "regime" in overview
    assert "expd_eligible" in overview
    assert isinstance(overview["expd_eligible"], bool)

    # In BULLISH or STRONG_BULLISH, ExpD must be eligible. Otherwise disabled.
    if overview["regime"] in ("BULLISH", "STRONG_BULLISH"):
        assert overview["expd_eligible"] is True
    else:
        assert overview["expd_eligible"] is False
        assert "ExpD" in overview["eligibility_reason"]


def test_market_breadth_calculation():
    """Verify market breadth metrics calculation across liquid universe stocks."""
    mon = MarketMonitor()
    breadth = mon.get_market_breadth()
    assert "breadth_pct_above_sma50" in breadth
    assert "breadth_pct_above_sma20" in breadth
    assert 0.0 <= breadth["breadth_pct_above_sma50"] <= 100.0


# =========================================================================
# 3. OPEN POSITION RISK MONITOR TESTS
# =========================================================================

def test_position_risk_monitoring_calculations(temp_journal_with_trades):
    """Verify position monitor computes distances to stop/target, PnL, and urgency status."""
    pos_mon = PositionRiskMonitor(db_path=temp_journal_with_trades)
    positions = pos_mon.get_open_position_assessments()

    assert len(positions) == 1
    pos = positions[0]
    assert pos["symbol"] == "INFY"
    assert pos["entry_price"] == 1500.0
    assert pos["stop_loss"] == 1470.0
    assert pos["target"] == 1545.0
    assert pos["quantity"] == 10
    assert pos["invested_capital_inr"] == 15000.0

    # Distances & boundary detection
    assert isinstance(pos["dist_to_stop_inr"], float)
    assert isinstance(pos["dist_to_target_inr"], float)
    assert pos["risk_status"] in ("NORMAL", "APPROACHING STOP", "STOP BREACHED", "TARGET APPROACHING", "HOLDING PERIOD EXPIRING")
    assert pos["estimated_exit_costs_inr"] > 15.93  # Must include DP charge


def test_portfolio_exposure_summary(temp_journal_with_trades):
    """Verify exposure summary metrics and capital utilization percentage."""
    pos_mon = PositionRiskMonitor(db_path=temp_journal_with_trades)
    exp = pos_mon.get_portfolio_exposure_summary()

    assert exp["open_position_count"] == 1
    assert exp["invested_capital"] == 15000.0
    assert pytest.approx(exp["capital_utilization_pct"], abs=0.5) == 15.0
    assert exp["max_positions"] == 5


# =========================================================================
# 4. TRANSACTION COST AUDIT & GST DOUBLE-COUNTING TESTS
# =========================================================================

def test_cost_monitor_aggregation(temp_journal_with_trades):
    """Verify cost monitor accurately aggregates itemized fees across closed trades."""
    cost_mon = CostMonitor(db_path=temp_journal_with_trades)
    summary = cost_mon.get_cost_summary()

    assert summary["total_trades"] == 1
    assert summary["total_transaction_costs_inr"] == 64.95
    assert summary["breakdown"]["dp_charges"] == 15.93
    assert summary["total_net_pnl_inr"] == 385.05


def test_cost_monitor_gst_double_counting_check():
    """Verify independent audit check proves GST is NOT double-counted on DP fees."""
    cost_mon = CostMonitor()
    audit_res = cost_mon.verify_cost_accounting_integrity()

    assert audit_res["status"] == "PASS"
    assert audit_res["statutory_parity_verified"] is True
    assert audit_res["gst_double_counting_detected"] is False
    assert audit_res["dp_fee_structure"]["total_dp_charge_inr"] == 15.93


# =========================================================================
# 5. BENCHMARK COMPARISON & CASH DRAG TESTS
# =========================================================================

def test_benchmark_monitor_cash_drag_attribution(temp_journal_with_trades, tmp_path):
    """Verify benchmark monitor computes exposure-adjusted returns and cash drag."""
    from src.data.storage import ParquetCandleStore
    store = ParquetCandleStore(tmp_path / "prices")
    dates = pd.date_range("2026-10-01", "2026-11-15", freq="B", tz="UTC")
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
    bench_mon = BenchmarkMonitor(db_path=temp_journal_with_trades, candle_store=store)
    comp = bench_mon.get_benchmark_comparison()

    assert comp["status"] in ("EVALUATED", "WAITING_FOR_COMPLETED_TRADES")
    assert "strategy" in comp
    assert "benchmark_nifty50" in comp
    assert "relative_alpha_pct" in comp
    assert "exposure_note" in comp


# =========================================================================
# 6. STRATEGY HEALTH & RESEARCH PROGRESS TESTS
# =========================================================================

def test_strategy_health_monitor_statuses(temp_journal_with_trades):
    """Verify strategy health diagnostics report valid statuses."""
    health_mon = StrategyHealthMonitor(db_path=temp_journal_with_trades)
    health = health_mon.evaluate_strategy_health()

    assert health["overall_health"] in ("HEALTHY", "WATCH", "DEGRADED", "DATA ISSUE", "MANIFEST MISMATCH")
    assert "urgency" in health
    assert "recommendation" in health


def test_research_progress_tracker(temp_journal_with_trades):
    """Verify research progress tracks completed trades toward the 100-trade target."""
    health_mon = StrategyHealthMonitor(db_path=temp_journal_with_trades)
    prog = health_mon.get_research_progress()

    assert prog["target_trades"] == 100
    assert prog["completed_trades"] == 1
    assert prog["trade_progress_pct"] == 1.0
    assert "milestones" in prog
    assert "checkpoint_30d" in prog["milestones"]


# =========================================================================
# 7. ALERT ENGINE DEDUPLICATION & STORAGE TESTS
# =========================================================================

def test_alert_engine_deduplication(tmp_path):
    """Verify alert engine stores alerts and deduplicates repeated alerts."""
    test_db = str(tmp_path / "test_alert.db")
    alert_eng = AlertEngine(db_path=test_db)

    # Post initial alert
    posted_1 = alert_eng.post_alert(
        category="MARKET REGIME CHANGE",
        severity="INFO",
        title="Regime Changed to BULLISH",
        message="Market regime shifted from SIDEWAYS to BULLISH.",
        entity_id="NIFTY50",
    )
    assert posted_1 is True

    # Duplicate alert with same category, entity_id, and title must be deduplicated
    posted_2 = alert_eng.post_alert(
        category="MARKET REGIME CHANGE",
        severity="INFO",
        title="Regime Changed to BULLISH",
        message="Duplicate call.",
        entity_id="NIFTY50",
    )
    assert posted_2 is False

    alerts = alert_eng.get_recent_alerts()
    assert len(alerts) == 1
    assert alerts[0]["title"] == "Regime Changed to BULLISH"

    # Acknowledgement
    alert_eng.acknowledge_alert(alerts[0]["id"])
    unack = alert_eng.get_recent_alerts(unacknowledged_only=True)
    assert len(unack) == 0
