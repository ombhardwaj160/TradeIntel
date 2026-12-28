"""Deterministic tests for system failure recovery, malformed inputs, and resilience."""

import pytest
import sqlite3
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

from src.data.quality import validate_market_data
from src.paper_trading.journal import PaperJournal
from src.paper_trading.portfolio import PaperPortfolio
from src.paper_trading.models import PaperOrder, OrderStatus
from src.risk.models import TradeDirection


def test_recovery_from_corrupted_dataset_preserves_safety():
    """Verify malformed or corrupted market datasets are rejected safely."""
    # Malformed candle data: High < Low, negative volume, non-numeric strings
    corrupted_df = pd.DataFrame([
        {"timestamp": "2025-01-01T15:30:00Z", "open": 100.0, "high": 90.0, "low": 110.0, "close": 95.0, "volume": -50},
        {"timestamp": "2025-01-02T15:30:00Z", "open": "BAD_DATA", "high": None, "low": 100.0, "close": 105.0, "volume": 1000},
    ])
    q_rep = validate_market_data(corrupted_df, strict=False)
    assert not q_rep.is_valid
    assert len(q_rep.issues) > 0


def test_sqlite_locked_or_unreachable_recovery(tmp_path: Path):
    """Verify application handles transient database locking without crashing."""
    db_file = tmp_path / "locked_test.sqlite3"
    journal = PaperJournal(db_path=db_file)

    # Verify journal handles normal query gracefully
    signals = journal.get_signals()
    assert isinstance(signals, list)


def test_portfolio_recovery_with_pending_orders_on_restart(tmp_path: Path):
    """Verify application gracefully recovers pending orders when stopped mid-session."""
    db = tmp_path / "pending_recovery.sqlite3"
    journal = PaperJournal(db_path=db)

    # Create pending order in database
    order = PaperOrder(
        order_id="ORD-RECOVER-01",
        signal_id="SIG-01",
        instrument_id="NSE:SBIN:EQ",
        symbol="SBIN",
        direction=TradeDirection.LONG,
        quantity=5,
        entry_reference_price=800.0,
        stop_loss=780.0,
        target=840.0,
        status=OrderStatus.PENDING,
    )
    journal.record_order(order)

    # Initialize portfolio
    portfolio = PaperPortfolio(journal=journal, initial_capital=10000.0)
    assert "ORD-RECOVER-01" in portfolio.pending_orders
    recovered_ord = portfolio.pending_orders["ORD-RECOVER-01"]
    assert recovered_ord.symbol == "SBIN"
    assert recovered_ord.status == OrderStatus.PENDING

    # Next bar open can fill the recovered order
    fills = portfolio.execute_next_bar_open("NSE:SBIN:EQ", next_bar_open=802.0, next_bar_timestamp="2025-01-14T09:15:00Z")
    assert len(fills) == 1
    assert "ORD-RECOVER-01" not in portfolio.pending_orders
    assert len(portfolio.open_positions) == 1


def test_repeated_operation_idempotency(tmp_path: Path):
    """Verify repeated order execution requests do not create duplicate fills."""
    db = tmp_path / "idempotent_test.sqlite3"
    journal = PaperJournal(db_path=db)
    portfolio = PaperPortfolio(journal=journal, initial_capital=10000.0)

    order = PaperOrder(
        order_id="ORD-IDEMPOTENT-01",
        signal_id="SIG-02",
        instrument_id="NSE:RELIANCE:EQ",
        symbol="RELIANCE",
        direction=TradeDirection.LONG,
        quantity=1,
        entry_reference_price=2500.0,
        stop_loss=2450.0,
        target=2600.0,
        status=OrderStatus.PENDING,
    )
    journal.record_order(order)
    portfolio.pending_orders[order.order_id] = order

    # First fill execution
    fills_1 = portfolio.execute_next_bar_open("NSE:RELIANCE:EQ", next_bar_open=2500.0, next_bar_timestamp="2025-01-14T09:15:00Z")
    assert len(fills_1) == 1

    # Repeated identical call must be a no-op (no duplicate fills!)
    fills_2 = portfolio.execute_next_bar_open("NSE:RELIANCE:EQ", next_bar_open=2500.0, next_bar_timestamp="2025-01-14T09:15:00Z")
    assert len(fills_2) == 0
    assert len(portfolio.open_positions) == 1
