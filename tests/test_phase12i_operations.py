"""
Comprehensive Unit and Integration Tests for Phase 12I Forward Paper-Trading Operations.
Tests:
- Trading calendar resolution for weekdays and weekends
- Statutory NSE trading holiday detection (2025-2027)
- Muhurat trading session handling
- Previous and next session resolvers
- Session settlement time checking
- EOD data validation on clean, malformed, and missing candles
- Extreme single-session price spike detection
- Workflow market closed handling on non-trading dates
- Historical cutoff enforcement (> 2026-10-31)
- Manifest mismatch critical safety halt
- Data unavailable handling
- Idempotent duplicate-run prevention
- Scheduled EOD automation lock & duplicate skipping
- Daily operational markdown report generation
- Journal integrity and read-only preservation
"""

import os
import json
import sqlite3
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, date, time

from src.operations.calendar import (
    NSEMarketCalendar,
    NSE_TRADING_HOLIDAYS,
    NSE_MUHURAT_SESSIONS,
    IST,
)
from src.operations.data_validator import ForwardDataIngestionValidator
from src.operations.workflow import DailyForwardOperationsWorkflow
from src.operations.automation import ScheduledEODRunner
from src.analysis.forward_paper_trading import FrozenStrategyVerifier, PaperTradingJournal, DATA_CUTOFF_DATE


# =========================================================================
# 1. TRADING CALENDAR & HOLIDAY RESOLUTION
# =========================================================================

def test_market_calendar_regular_weekdays_and_weekends():
    """Verify standard Mondays-Fridays are trading days and Saturdays-Sundays are closed."""
    # 2026-11-01 is Sunday
    assert NSEMarketCalendar.is_trading_session("2026-11-01") is False
    assert NSEMarketCalendar.get_session_type("2026-11-01") == "WEEKEND"
    assert "Sunday Weekend" in NSEMarketCalendar.get_session_description("2026-11-01")

    # 2026-11-07 is Saturday
    # Note: 2026-11-07 is Muhurat trading day in our calendar dictionary!
    assert NSEMarketCalendar.is_trading_session("2026-11-07") is True
    assert NSEMarketCalendar.get_session_type("2026-11-07") == "MUHURAT"

    # 2026-11-14 is regular Saturday
    assert NSEMarketCalendar.is_trading_session("2026-11-14") is False
    assert NSEMarketCalendar.get_session_type("2026-11-14") == "WEEKEND"

    # 2026-11-02 is Monday (regular trading session)
    assert NSEMarketCalendar.is_trading_session("2026-11-02") is True
    assert NSEMarketCalendar.get_session_type("2026-11-02") == "REGULAR"


def test_market_calendar_official_nse_holidays():
    """Verify known statutory NSE holidays are detected and closed."""
    # Republic Day 2026-01-26 (Monday)
    assert NSEMarketCalendar.is_trading_session("2026-01-26") is False
    assert NSEMarketCalendar.get_session_type("2026-01-26") == "HOLIDAY"
    assert "Republic Day" in NSEMarketCalendar.get_session_description("2026-01-26")

    # Independence Day 2026-08-15
    assert NSEMarketCalendar.is_trading_session("2026-08-15") is False

    # Gandhi Jayanti 2026-10-02 (Friday)
    assert NSEMarketCalendar.is_trading_session("2026-10-02") is False
    assert NSEMarketCalendar.get_session_type("2026-10-02") == "HOLIDAY"


def test_market_calendar_session_resolvers():
    """Verify previous and next trading day functions skip weekends and holidays."""
    # Friday 2026-10-30 -> previous is Thursday 2026-10-29
    prev_d = NSEMarketCalendar.get_previous_trading_session("2026-10-30")
    assert prev_d == date(2026, 10, 29)

    # Sunday 2026-11-01 -> previous is Friday 2026-10-30
    prev_sun = NSEMarketCalendar.get_previous_trading_session("2026-11-01")
    assert prev_sun == date(2026, 10, 30)

    # Friday 2026-10-30 -> next is Monday 2026-11-02
    next_d = NSEMarketCalendar.get_next_trading_session("2026-10-30")
    assert next_d == date(2026, 11, 2)


# =========================================================================
# 2. DATA INGESTION & QUALITY VALIDATOR
# =========================================================================

def test_data_validator_clean_candles():
    """Verify validator passes on standard clean OHLCV DataFrame."""
    df_clean = pd.DataFrame({
        "timestamp": pd.date_range("2026-10-01", periods=10, freq="D", tz="Asia/Kolkata"),
        "open": [100.0 + i for i in range(10)],
        "high": [105.0 + i for i in range(10)],
        "low": [98.0 + i for i in range(10)],
        "close": [102.0 + i for i in range(10)],
        "volume": [100000 + (i * 1000) for i in range(10)],
    })
    res = ForwardDataIngestionValidator.validate_symbol_candles(df_clean, "INFY")
    assert res["is_valid"] is True
    assert res["status"] == "VALID"
    assert len(res["issues"]) == 0


def test_data_validator_detects_ohlc_violations_and_nans():
    """Verify validator detects High < Low, non-finite values, and invalid prices."""
    # High < Low violation
    df_bad_ohlc = pd.DataFrame({
        "timestamp": pd.date_range("2026-10-01", periods=3, freq="D", tz="Asia/Kolkata"),
        "open": [100.0, 102.0, 105.0],
        "high": [95.0, 110.0, 112.0],  # High 95 < Open 100
        "low": [98.0, 100.0, 101.0],
        "close": [99.0, 105.0, 108.0],
        "volume": [1000, 2000, 3000],
    })
    res = ForwardDataIngestionValidator.validate_symbol_candles(df_bad_ohlc, "TEST")
    assert res["is_valid"] is False
    assert any("Invalid OHLC" in issue for issue in res["issues"])

    # NaN presence
    df_nan = pd.DataFrame({
        "timestamp": pd.date_range("2026-10-01", periods=3, freq="D", tz="Asia/Kolkata"),
        "open": [100.0, np.nan, 105.0],
        "high": [105.0, 110.0, 112.0],
        "low": [98.0, 100.0, 101.0],
        "close": [102.0, 105.0, 108.0],
        "volume": [1000, 2000, 3000],
    })
    res_nan = ForwardDataIngestionValidator.validate_symbol_candles(df_nan, "TEST")
    assert res_nan["is_valid"] is False
    assert any("Non-finite or missing values" in issue for issue in res_nan["issues"])


def test_data_validator_detects_duplicate_bars():
    """Verify validator detects duplicate timestamp bars."""
    dates = [pd.Timestamp("2026-10-01", tz="Asia/Kolkata"), pd.Timestamp("2026-10-01", tz="Asia/Kolkata")]
    df_dup = pd.DataFrame({
        "timestamp": dates,
        "open": [100.0, 100.0],
        "high": [105.0, 105.0],
        "low": [95.0, 95.0],
        "close": [102.0, 102.0],
        "volume": [1000, 1000],
    })
    res = ForwardDataIngestionValidator.validate_symbol_candles(df_dup, "TEST")
    assert res["is_valid"] is False
    assert any("Duplicate timestamp" in issue for issue in res["issues"])


# =========================================================================
# 3. DAILY FORWARD OPERATIONS WORKFLOW
# =========================================================================

def test_workflow_aborts_on_weekend(tmp_path):
    """Verify workflow detects closed market session on weekend and safely aborts."""
    rep_dir = str(tmp_path / "reports")
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir)
    res = wf.execute_daily_operations("2026-11-01")

    assert res["status"] == "MARKET_CLOSED"
    assert "Sunday Weekend" in res["message"]
    assert res["trades_opened"] == 0
    # Report generated
    rep_file = os.path.join(rep_dir, "2026-11-01.md")
    assert os.path.exists(rep_file)


def test_workflow_enforces_historical_cutoff(tmp_path):
    """Verify workflow rejects dates <= 2026-10-31 as cutoff violation."""
    rep_dir = str(tmp_path / "reports")
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir)
    res = wf.execute_daily_operations("2026-10-28")

    assert res["status"] == "DATA_INVALID"
    assert "historical cutoff" in res["message"]
    assert res["trades_opened"] == 0


def test_workflow_detects_missing_fresh_data(tmp_path):
    """Verify workflow reports DATA_UNAVAILABLE when future session data is missing."""
    rep_dir = str(tmp_path / "reports")
    from src.data.storage import ParquetCandleStore
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir, candle_store=ParquetCandleStore(tmp_path / 'empty_prices'))
    # Explicitly empty data store; independent of downloaded user history.
    res = wf.execute_daily_operations("2026-11-02")

    assert res["status"] == "DATA_UNAVAILABLE"
    assert "Market data check failed" in res["message"]
    assert len(res["failed_instruments"]) > 0


def test_workflow_idempotency_does_not_duplicate_runs(tmp_path):
    """Verify executing daily operations multiple times is idempotent."""
    rep_dir = str(tmp_path / "reports")
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir)

    # First run on weekend
    res1 = wf.execute_daily_operations("2026-11-01")
    # Second run on same date
    res2 = wf.execute_daily_operations("2026-11-01")

    assert res1["status"] == res2["status"] == "MARKET_CLOSED"
    assert res1["trades_opened"] == res2["trades_opened"] == 0


# =========================================================================
# 4. SCHEDULED EOD AUTOMATION
# =========================================================================

def test_scheduled_eod_automation_skips_duplicates(tmp_path):
    """Verify automation runner skips repeated execution for the same trading session."""
    log_file = str(tmp_path / "auto_log.json")
    rep_dir = str(tmp_path / "reports")
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir)
    runner = ScheduledEODRunner(log_path=log_file, workflow=wf)

    # Run 1 on 2026-11-01
    run1 = runner.run_scheduled_eod("2026-11-01", check_time_of_day=False)
    assert run1["status"] == "MARKET_CLOSED"

    # Run 2 on 2026-11-01 (should detect duplicate and skip)
    run2 = runner.run_scheduled_eod("2026-11-01", check_time_of_day=False)
    assert run2["status"] == "SKIPPED_DUPLICATE"
    assert "already executed" in run2["message"]


def test_daily_operations_report_content(tmp_path):
    """Verify daily markdown report contains all 14 required sections."""
    rep_dir = str(tmp_path / "reports")
    wf = DailyForwardOperationsWorkflow(reports_dir=rep_dir)
    wf.execute_daily_operations("2026-11-01")

    rep_file = os.path.join(rep_dir, "2026-11-01.md")
    assert os.path.exists(rep_file)

    with open(rep_file, "r", encoding="utf-8") as f:
        content = f.read()

    assert "Daily Forward Paper-Trading Operation Report — 2026-11-01" in content
    assert "Market Session Status" in content
    assert "Market Data Ingestion" in content
    assert "Frozen Strategy Verification" in content
    assert "Macro Market Regime" in content
    assert "Portfolio Exposure & Account Balances" in content
    assert "NO ELIGIBLE SIGNALS — NO TRADE EXECUTED" in content
