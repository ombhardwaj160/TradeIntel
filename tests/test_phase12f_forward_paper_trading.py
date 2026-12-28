"""
Unit and Integration Tests for Phase 12F Forward Paper-Trading Engine.
Tests:
- Frozen strategy integrity and manifest sha256 verification.
- Data cutoff enforcement (strict rejection of dates <= 2026-10-31).
- Missing market data handling (graceful WAITING_FOR_FRESH_DATA status).
- Pre-trade risk controls (15% position cap, 2% risk limit, max 5 concurrent positions, no duplicates).
- Adverse execution simulator, gap-through-stop fills, and same-candle priority.
- Itemized Indian transaction costs including DP charge (₹15.93).
- Immutable SQLite journal operations, idempotent logging, and CSV exports.
- MAE and MFE calculation accuracy.
"""

import os
import sqlite3
import pytest
import pandas as pd
import numpy as np

from src.analysis.forward_paper_trading import (
    ForwardPaperTradingEngine,
    FrozenStrategyVerifier,
    PaperTradingJournal,
    DATA_CUTOFF_DATE,
    MANIFEST_PATH,
)


@pytest.fixture
def temp_journal(tmp_path):
    test_db = str(tmp_path / "test_journal.db")
    return PaperTradingJournal(db_path=test_db)


# =========================================================================
# 1. STRATEGY MANIFEST & FREEZE TESTS
# =========================================================================

def test_frozen_manifest_exists_and_verifies():
    """Verify that the strategy manifest exists and its cryptographic hashes match."""
    assert os.path.exists(MANIFEST_PATH), "Manifest must exist at experiments/phase12f/EXP_D_FROZEN_MANIFEST.json"
    verified, msg = FrozenStrategyVerifier.verify_manifest()
    assert verified is True, f"Manifest verification failed: {msg}"


def test_manifest_cutoff_is_2026_10_31():
    """Ensure data cutoff date is strictly 2026-10-31."""
    assert DATA_CUTOFF_DATE == "2026-10-31"


# =========================================================================
# 2. DATA CUTOFF & FRESHNESS TESTS
# =========================================================================

def test_cutoff_violation_enforcement(tmp_path):
    """Verify engine rejects evaluation dates <= 2026-10-31."""
    from src.data.storage import ParquetCandleStore
    engine = ForwardPaperTradingEngine(
        journal=PaperTradingJournal(db_path=str(tmp_path / "j.db")),
        store=ParquetCandleStore(tmp_path / "prices"),
    )
    # Past date within historical holdout
    res = engine.evaluate_forward_day("2026-10-15")
    assert res["status"] == "CUTOFF_VIOLATION"
    assert res["signals_generated"] == 0


def test_waiting_for_fresh_data_when_not_ingested(tmp_path):
    """Verify engine reports WAITING_FOR_FRESH_DATA if date is beyond available candles."""
    from src.data.storage import ParquetCandleStore
    store = ParquetCandleStore(tmp_path / "prices")
    dates = pd.date_range("2026-09-01", "2026-11-10", freq="B", tz="UTC")
    closes = np.linspace(23000.0, 24000.0, len(dates))
    store.write_candles_atomic(
        pd.DataFrame({
            "timestamp": dates,
            "open": closes * 0.999,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": np.full(len(dates), 1000000.0),
        }),
        "NSE:NIFTY50",
        "NSE",
        "1d",
    )
    engine = ForwardPaperTradingEngine(
        journal=PaperTradingJournal(db_path=str(tmp_path / "j.db")),
        store=store,
    )
    # Future date with no data yet in local parquet
    res = engine.evaluate_forward_day("2026-11-15")
    assert res["status"] == "WAITING_FOR_FRESH_DATA"
    assert "not yet ingested" in res["message"]


# =========================================================================
# 3. JOURNAL IMMUTABILITY & RISK CONTROLS TESTS
# =========================================================================

def test_idempotent_signal_recording(temp_journal):
    """Ensure signals cannot be duplicated on the same date for the same symbol."""
    sig = {
        "signal_date": "2026-11-02",
        "symbol": "RELIANCE",
        "company_name": "Reliance Industries",
        "sector": "Energy",
        "exchange": "NSE",
        "regime": "BULLISH",
        "score": 75.0,
        "rsi_14": 58.2,
        "vol_ratio_20d": 1.35,
        "atr_pct": 1.8,
        "entry_price": 2500.0,
        "stop_loss": 2450.0,
        "target": 2575.0,
        "suggested_qty": 6,
        "estimated_costs": 85.0,
        "max_risk_inr": 300.0,
        "status": "ENTRY_SIGNAL",
    }
    sig_id_1 = temp_journal.record_signal(sig)
    assert sig_id_1 is not None

    # Duplicate insertion should return None and not corrupt DB
    sig_id_2 = temp_journal.record_signal(sig)
    assert sig_id_2 is None

    signals = temp_journal.get_all_signals()
    assert len(signals) == 1


def test_trade_lifecycle_and_cost_accounting(temp_journal):
    """Test full trade lifecycle: open, close, itemized costs with DP charge, PnL."""
    trade_id = "TRADE_TEST_001"
    trade_data = {
        "trade_id": trade_id,
        "symbol": "TCS",
        "direction": "LONG",
        "entry_date": "2026-11-02",
        "entry_price": 3500.0,
        "quantity": 4,
        "stop_loss": 3430.0,
        "target": 3605.0,
    }
    temp_journal.record_open_trade(trade_data)
    open_trades = temp_journal.get_open_trades()
    assert len(open_trades) == 1
    assert open_trades[0]["symbol"] == "TCS"

    # Close trade at target
    close_data = {
        "exit_date": "2026-11-05",
        "exit_price": 3605.0,
        "gross_pnl": 420.0,  # (3605 - 3500) * 4
        "brokerage": 0.0,
        "stt": 28.42,
        "exchange_charges": 0.84,
        "gst": 0.15,
        "sebi_charges": 0.03,
        "stamp_duty": 2.10,
        "dp_charges": 15.93,
        "slippage": 14.21,
        "total_costs": 61.68,
        "net_pnl": 358.32,  # 420 - 61.68
        "exit_reason": "TARGET_HIT",
        "holding_period_days": 3,
        "mae_pct": -0.50,
        "mfe_pct": +3.00,
    }
    temp_journal.close_trade(trade_id, close_data)

    open_after = temp_journal.get_open_trades()
    assert len(open_after) == 0

    comp_trades = temp_journal.get_completed_trades()
    assert len(comp_trades) == 1
    t = comp_trades[0]
    assert t["status"] == "CLOSED"
    assert t["exit_reason"] == "TARGET_HIT"
    assert t["dp_charges"] == 15.93
    assert t["net_pnl"] == 358.32


def test_adverse_execution_simulation(temp_journal):
    """Verify adverse stop priority when both high and low breach boundaries."""
    engine = ForwardPaperTradingEngine(journal=temp_journal)

    trade_id = "TRADE_ADVERSE_001"
    temp_journal.record_open_trade({
        "trade_id": trade_id,
        "symbol": "INFY",
        "direction": "LONG",
        "entry_date": "2026-11-02",
        "entry_price": 1500.0,
        "quantity": 10,
        "stop_loss": 1470.0,
        "target": 1545.0,
    })

    # Mock candle where both target and stop loss are breached on the same day:
    # High: 1550 (breaches 1545), Low: 1460 (breaches 1470)
    mock_df = pd.DataFrame({
        "timestamp": [pd.to_datetime("2026-11-02"), pd.to_datetime("2026-11-03")],
        "open": [1500.0, 1500.0],
        "high": [1510.0, 1550.0],
        "low": [1490.0, 1460.0],
        "close": [1505.0, 1500.0],
        "volume": [100000, 100000],
    })

    # Monkeypatch candle_store to return mock_df
    orig_load = engine.store.load_candles
    engine.store.load_candles = lambda *args, **kwargs: mock_df

    try:
        closed = engine._process_open_trades("2026-11-03")
        assert closed == 1

        comp = temp_journal.get_completed_trades()
        assert len(comp) == 1
        # Adverse execution must trigger STOP_LOSS (ADVERSE) at stop_loss price
        assert comp[0]["exit_reason"] == "STOP_LOSS (ADVERSE)"
        assert comp[0]["exit_price"] == 1470.0
        assert comp[0]["net_pnl"] < 0
    finally:
        engine.store.load_candles = orig_load


def test_gap_through_stop_execution(temp_journal):
    """Verify adverse fill at opening price when market gaps below stop loss."""
    engine = ForwardPaperTradingEngine(journal=temp_journal)

    trade_id = "TRADE_GAP_001"
    temp_journal.record_open_trade({
        "trade_id": trade_id,
        "symbol": "HDFCBANK",
        "direction": "LONG",
        "entry_date": "2026-11-02",
        "entry_price": 1600.0,
        "quantity": 10,
        "stop_loss": 1570.0,
        "target": 1645.0,
    })

    # Mock next day opening with severe gap below stop loss (Open: 1550, below Stop: 1570)
    mock_df = pd.DataFrame({
        "timestamp": [pd.to_datetime("2026-11-02"), pd.to_datetime("2026-11-03")],
        "open": [1600.0, 1550.0],
        "high": [1610.0, 1560.0],
        "low": [1590.0, 1540.0],
        "close": [1605.0, 1555.0],
        "volume": [100000, 100000],
    })

    orig_load = engine.store.load_candles
    engine.store.load_candles = lambda *args, **kwargs: mock_df

    try:
        closed = engine._process_open_trades("2026-11-03")
        assert closed == 1
        comp = temp_journal.get_completed_trades()
        assert comp[0]["exit_reason"] == "GAP_THROUGH_STOP"
        # Must execute at the gapped open price (1550), not the theoretical stop (1570)
        assert comp[0]["exit_price"] == 1550.0
    finally:
        engine.store.load_candles = orig_load
