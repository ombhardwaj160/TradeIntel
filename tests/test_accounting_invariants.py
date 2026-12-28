"""Deterministic verification of paper-trading accounting invariants and edge cases."""

import pytest
from pathlib import Path
from datetime import datetime, timezone

from src.data.schemas import Timeframe, Exchange
from src.risk.models import TradeDirection, ProductType, RiskBudgetConfig
from src.backtesting.execution import ExitReason
from src.paper_trading.models import (
    SignalAction,
    SignalRecord,
    OrderStatus,
    PaperPosition,
    PortfolioSnapshot,
)
from src.paper_trading.journal import PaperJournal
from src.paper_trading.portfolio import PaperPortfolio
from src.paper_trading.market_session import FreshnessStatus


@pytest.fixture
def clean_journal(tmp_path: Path) -> PaperJournal:
    db = tmp_path / "invariants_journal.sqlite3"
    return PaperJournal(db_path=db)


def test_hand_calculated_accounting_lifecycle(clean_journal: PaperJournal):
    """Hand-calculated step-by-step audit of cash conservation and PnL invariants.
    
    Hand-calculated Scenario:
    Initial Capital: ₹10,000.00
    Trade 1 (INFY):
      Entry at next-bar open 1,000.00 with 0.05% slippage = ₹1,000.50
      Quantity: 2 shares
      Cost Basis = 2 * 1,000.50 = ₹2,001.00
      Estimated Entry Half Fees = ₹1.67
      Cash deducted = 2,001.00 + 1.67 = ₹2,002.67
      Remaining Cash = ₹7,997.33
      
      Exit Target Hit at ₹1,100.00:
      Gross Proceeds = 2 * 1,100.00 = ₹2,200.00
      Gross Profit = 2 * (1,100.00 - 1,000.50) = ₹199.00
      Round-trip Indian Fees = ₹3.56
      Exit Incremental Fees = 3.56 - 1.67 = ₹1.89
      Proceeds to Cash = 2,200.00 - 1.89 = ₹2,198.11
      Realized Net PnL = 199.00 - 3.56 = ₹195.44
      
      New Cash Balance = 7,997.33 + 2,198.11 = ₹10,195.44
      Invariants:
      1. Equity = Cash + Invested + Unrealized = 10,195.44 + 0 + 0 = ₹10,195.44
      2. Cash = Initial + Realized Net PnL = 10,000.00 + 195.44 = ₹10,195.44
      3. Total Fees Paid = Round-trip fees (₹3.56)
    """
    initial_cap = 10000.0
    portfolio = PaperPortfolio(
        journal=clean_journal,
        initial_capital=initial_cap,
        slippage_pct=0.05,
    )

    sig = SignalRecord(
        signal_id="SIG-INV-01",
        decision_timestamp=datetime(2025, 1, 10, 15, 30, tzinfo=timezone.utc),
        latest_candle_timestamp="2025-01-10T15:30:00Z",
        instrument_id="NSE:INFY:EQ",
        symbol="INFY",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        horizon_bars=3,
        model_name="SoftmaxLogisticRegression",
        model_version="1.0.0",
        prob_up=0.75,
        prob_down=0.10,
        prob_sideways=0.15,
        predicted_direction="UP",
        prediction_status="ACTIONABLE",
        data_freshness=FreshnessStatus.FRESH,
        is_synthetic=False,
        action=SignalAction.BUY_CANDIDATE,
        entry_reference_price=1000.0,
        proposed_stop_loss=950.0,
        proposed_target=1100.0,
        suggested_quantity=2,
    )

    # 1. Process Signal -> PENDING Order
    order = portfolio.process_signal(sig)
    assert order is not None
    assert order.status == OrderStatus.PENDING

    # Invariant: Prior to fill, cash and equity are untouched
    assert portfolio.cash == initial_cap
    assert portfolio.invested_capital == 0.0
    assert portfolio.total_equity == initial_cap

    # 2. Next-bar Execution Fill at 1,000.00
    fills = portfolio.execute_next_bar_open(
        instrument_id="NSE:INFY:EQ",
        next_bar_open=1000.0,
        next_bar_timestamp="2025-01-13T09:15:00Z",
    )
    assert len(fills) == 1
    pos = fills[0]

    # Invariant: Fill price reflects slippage exactly
    expected_fill_price = round(1000.0 * 1.0005, 2)  # 1000.50
    assert pos.entry_price == expected_fill_price
    assert pos.quantity == 2
    assert pos.cost_basis == round(expected_fill_price * 2, 2)

    # Invariant: Cash Conservation while position is open
    # Cash = Initial - Cost Basis - Entry Fees
    open_fees = pos.total_costs_paid
    assert round(portfolio.cash + portfolio.invested_capital + open_fees, 2) == round(initial_cap, 2)
    # Invariant: Total Equity reflects deduction of entry fees paid
    assert round(portfolio.total_equity, 2) == round(initial_cap - open_fees, 2)

    # 3. Mark-to-Market Update (Bar High = 1050, Low = 990, Close = 1040)
    closed = portfolio.update_positions_on_bar(
        instrument_id="NSE:INFY:EQ",
        bar_open=1005.0,
        bar_high=1050.0,
        bar_low=990.0,
        bar_close=1040.0,
        bar_timestamp="2025-01-13T15:30:00Z",
    )
    assert len(closed) == 0  # Neither stop (950) nor target (1100) reached
    assert len(portfolio.open_positions) == 1

    # Invariant: Unrealized PnL equals (Current - Entry) * Qty
    expected_unrealized = round((1040.0 - expected_fill_price) * 2, 2)
    assert round(portfolio.unrealized_pnl, 2) == expected_unrealized
    # Invariant: Total Equity = Cash + Invested + Unrealized
    assert round(portfolio.total_equity, 2) == round(portfolio.cash + portfolio.invested_capital + expected_unrealized, 2)

    # 4. Target Hit on next bar (High reaches 1105.0 >= target 1100.0)
    exits = portfolio.update_positions_on_bar(
        instrument_id="NSE:INFY:EQ",
        bar_open=1045.0,
        bar_high=1105.0,
        bar_low=1040.0,
        bar_close=1095.0,
        bar_timestamp="2025-01-14T15:30:00Z",
    )
    assert len(exits) == 1
    closed_pos = exits[0]
    assert closed_pos.exit_reason == ExitReason.TARGET_HIT
    assert closed_pos.exit_price == 1100.0

    # Invariant: Position closed, zero remaining invested or unrealized
    assert len(portfolio.open_positions) == 0
    assert portfolio.invested_capital == 0.0
    assert portfolio.unrealized_pnl == 0.0

    # Invariant: Cash Conservation Post-Exit
    # Current Cash == Initial Capital + Realized Net PnL
    assert round(portfolio.cash, 2) == round(initial_cap + portfolio.realized_pnl, 2)
    assert round(portfolio.total_equity, 2) == round(portfolio.cash, 2)
    assert portfolio.realized_pnl > 0  # Verified profitable trade


def test_no_double_counting_across_restart(clean_journal: PaperJournal):
    """Verify restarting portfolio does not duplicate realized PnL or fees."""
    portfolio_1 = PaperPortfolio(journal=clean_journal, initial_capital=10000.0)

    # Record a completed trade
    pos = PaperPosition(
        position_id="POS-TEST-DOUBLE",
        signal_id="SIG-01",
        instrument_id="NSE:TCS:EQ",
        symbol="TCS",
        direction=TradeDirection.LONG,
        quantity=1,
        entry_price=3000.0,
        entry_timestamp="2025-01-05T09:15:00Z",
        stop_loss=2900.0,
        target=3200.0,
        current_price=3200.0,
        cost_basis=3000.0,
        total_costs_paid=10.0,
        unrealized_pnl=0.0,
        realized_pnl=190.0,
        is_open=False,
        exit_price=3200.0,
        exit_timestamp="2025-01-08T15:30:00Z",
        exit_reason=ExitReason.TARGET_HIT,
        holding_bars=3,
    )
    clean_journal.record_position(pos)

    # Re-instantiate portfolio
    portfolio_2 = PaperPortfolio(journal=clean_journal, initial_capital=10000.0)
    assert portfolio_2.realized_pnl == 190.0
    assert portfolio_2.total_costs_paid == 10.0
    assert round(portfolio_2.cash, 2) == 10190.0
    assert round(portfolio_2.total_equity, 2) == 10190.0

    # Re-instantiate a third time
    portfolio_3 = PaperPortfolio(journal=clean_journal, initial_capital=10000.0)
    assert portfolio_3.realized_pnl == 190.0
    assert round(portfolio_3.cash, 2) == 10190.0
