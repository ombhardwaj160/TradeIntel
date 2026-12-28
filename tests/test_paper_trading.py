"""Comprehensive deterministic tests for Paper Trading and Signal Monitoring system."""

import pytest
import uuid
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta, date, time
from zoneinfo import ZoneInfo
from pathlib import Path

from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.manifest import DatasetManifest
from src.risk.models import TradeDirection, RiskBudgetConfig, ProductType
from src.backtesting.execution import ExitReason
from src.ml.models import MajorityClassBaseline, SoftmaxLogisticRegression
from src.ml.targets import PriceDirection
from src.ml.prediction import AbstentionPolicyConfig, PredictionStatus
from src.paper_trading.market_session import (
    evaluate_market_freshness,
    can_safely_generate_prediction,
    FreshnessStatus,
    is_nse_trading_day,
    IST,
)
from src.paper_trading.models import (
    SignalAction,
    SignalRecord,
    PaperOrder,
    OrderStatus,
    PaperPosition,
    PortfolioSnapshot,
)
from src.paper_trading.journal import PaperJournal
from src.paper_trading.portfolio import PaperPortfolio
from src.paper_trading.signals import SignalGenerator
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.reports import generate_paper_trading_report


@pytest.fixture
def temp_journal(tmp_path: Path) -> PaperJournal:
    db_file = tmp_path / "test_paper_journal.sqlite3"
    return PaperJournal(db_path=db_file)


@pytest.fixture
def sample_daily_candles() -> pd.DataFrame:
    """Generate 100 deterministic daily bars for testing."""
    records = []
    base_price = 1000.0
    start_date = datetime(2025, 1, 1, 15, 30, tzinfo=timezone.utc)
    for i in range(100):
        t = start_date + timedelta(days=i)
        drift = 1.0 if (i % 5 != 0) else -2.0
        base_price += drift
        high = base_price + 5.0
        low = base_price - 4.0
        close = base_price + 1.0
        vol = 50000 + (i * 100)
        records.append({
            "timestamp": t.isoformat(),
            "open": base_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        })
    return pd.DataFrame(records)


def test_market_session_and_stale_data_rejection(sample_daily_candles: pd.DataFrame):
    """Verify that stale data is rejected with explicit reasons."""
    # Simulate evaluation time on 2025-10-01 (many months after sample ends)
    eval_time = datetime(2025, 10, 1, 16, 0, tzinfo=IST)
    state = evaluate_market_freshness(
        candles_df=sample_daily_candles,
        timeframe=Timeframe.D1,
        is_synthetic=False,
        provider_id="YFINANCE",
        evaluation_time=eval_time,
    )
    assert state.freshness_status == FreshnessStatus.STALE
    can_predict, reasons = can_safely_generate_prediction(state)
    assert not can_predict
    assert any("stale" in r.lower() for r in reasons)


def test_market_session_incomplete_candle_rejection(sample_daily_candles: pd.DataFrame):
    """Verify that a daily bar evaluated during active market hours is rejected as incomplete."""
    # Set latest candle timestamp to today
    today = date(2025, 6, 2)  # Monday
    latest_ts = datetime.combine(today, time(11, 30), tzinfo=IST).isoformat()
    df_incomplete = sample_daily_candles.copy()
    df_incomplete.loc[df_incomplete.index[-1], "timestamp"] = latest_ts

    # Evaluation time is mid-session at 11:45 IST
    eval_time = datetime.combine(today, time(11, 45), tzinfo=IST)
    state = evaluate_market_freshness(
        candles_df=df_incomplete,
        timeframe=Timeframe.D1,
        is_synthetic=False,
        provider_id="YFINANCE",
        evaluation_time=eval_time,
    )
    assert not state.is_latest_candle_complete
    can_predict, reasons = can_safely_generate_prediction(state)
    assert not can_predict
    assert any("incomplete" in r.lower() for r in reasons)


def test_synthetic_data_rejection_for_paper_signals(sample_daily_candles: pd.DataFrame):
    """Verify that synthetic market data is rejected from generating paper signals."""
    state = evaluate_market_freshness(
        candles_df=sample_daily_candles,
        timeframe=Timeframe.D1,
        is_synthetic=True,
    )
    assert state.freshness_status == FreshnessStatus.SYNTHETIC
    can_predict, reasons = can_safely_generate_prediction(state)
    assert not can_predict
    assert any("synthetic" in r.lower() for r in reasons)


def test_signal_generation_provenance_and_idempotency(temp_journal: PaperJournal, sample_daily_candles: pd.DataFrame):
    """Verify signal generation pipeline records complete provenance and avoids duplicate signals."""
    manifest = DatasetManifest(
        dataset_id="MAN-RELIANCE-D1",
        instrument_id="NSE:RELIANCE:EQ",
        symbol="RELIANCE",
        exchange="NSE",
        timeframe="1d",
        record_count=len(sample_daily_candles),
        start_timestamp_utc=str(sample_daily_candles["timestamp"].iloc[0]),
        end_timestamp_utc=str(sample_daily_candles["timestamp"].iloc[-1]),
        file_path="data/processed/NSE_RELIANCE_EQ_1d.parquet",
        checksum_sha256="abc123mockhash",
        source_provider="YFINANCE",
        is_synthetic=False,
    )

    # Use evaluation time immediately after latest candle
    latest_dt = pd.to_datetime(sample_daily_candles["timestamp"].iloc[-1]).to_pydatetime()
    eval_time = latest_dt + timedelta(minutes=30)

    # Train a baseline model
    model = MajorityClassBaseline()
    X = np.ones((len(sample_daily_candles) - 10, 16))
    y = [PriceDirection.UP.value] * len(X)
    classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]
    model.fit(X, y, classes=classes)

    sig_gen = SignalGenerator(journal=temp_journal)
    sig1 = sig_gen.generate_signal(
        candles_df=sample_daily_candles,
        manifest=manifest,
        model=model,
        model_version="1.0.0",
        walk_forward_f1=0.55,
        horizon_bars=3,
        evaluation_time=eval_time,
    )

    assert sig1.instrument_id == "NSE:RELIANCE:EQ"
    assert sig1.model_name == "Majority Class Baseline"
    assert sig1.model_version == "1.0.0"
    assert sig1.dataset_manifest_id == "MAN-RELIANCE-D1"
    assert sig1.decision_timestamp is not None
    assert sig1.horizon_bars == 3

    # Idempotency: generating the same signal twice shouldn't create duplicate journal rows
    signals_in_db_before = len(temp_journal.get_signals())
    # Save same signal again
    saved_again = temp_journal.record_signal(sig1)
    assert not saved_again  # Ignored due to unique constraint
    signals_in_db_after = len(temp_journal.get_signals())
    assert signals_in_db_after == signals_in_db_before


def test_portfolio_order_and_next_bar_open_fill(temp_journal: PaperJournal):
    """Verify that a BUY signal creates a PENDING order and executes strictly at next-bar open."""
    portfolio = PaperPortfolio(
        journal=temp_journal,
        initial_capital=10000.0,
        slippage_pct=0.05,
    )

    # Synthetic buy signal
    sig = SignalRecord(
        signal_id="SIG-TEST-01",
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
        predicted_direction=PriceDirection.UP,
        prediction_status=PredictionStatus.ACTIONABLE,
        data_freshness=FreshnessStatus.FRESH,
        is_synthetic=False,
        action=SignalAction.BUY_CANDIDATE,
        rejection_reasons=[],
        entry_reference_price=1000.0,
        proposed_stop_loss=950.0,
        proposed_target=1100.0,
        suggested_quantity=2,
        risk_per_trade_inr=100.0,
        estimated_costs=15.0,
        risk_reward_ratio=2.0,
    )

    # 1. Process signal -> creates PENDING order
    order = portfolio.process_signal(sig)
    assert order is not None
    assert order.status == OrderStatus.PENDING
    assert order.quantity == 2
    assert len(portfolio.pending_orders) == 1
    assert len(portfolio.open_positions) == 0

    # 2. Duplicate order prevention check
    duplicate_order = portfolio.process_signal(sig)
    assert duplicate_order is None  # Should not create duplicate order

    # 3. Simulate next bar open at 1005.0
    filled = portfolio.execute_next_bar_open(
        instrument_id="NSE:INFY:EQ",
        next_bar_open=1005.0,
        next_bar_timestamp="2025-01-13T09:15:00Z",
    )
    assert len(filled) == 1
    pos = filled[0]
    assert pos.symbol == "INFY"
    assert pos.quantity == 2
    # Fill price includes 0.05% slippage on 1005.0
    assert pos.entry_price > 1005.0
    assert pos.is_open
    assert len(portfolio.pending_orders) == 0
    assert len(portfolio.open_positions) == 1
    assert portfolio.cash < 10000.0  # Cash reduced by invested + costs


def test_position_exit_on_target_and_stop_collision(temp_journal: PaperJournal):
    """Verify adverse stop collision and clean target hits on paper positions."""
    portfolio = PaperPortfolio(
        journal=temp_journal,
        initial_capital=20000.0,
    )

    # Directly create an open position
    pos = PaperPosition(
        position_id="POS-COLLISION-TEST",
        signal_id="SIG-01",
        instrument_id="NSE:INFY:EQ",
        symbol="INFY",
        direction=TradeDirection.LONG,
        quantity=5,
        entry_price=1500.0,
        entry_timestamp="2025-01-13T09:15:00Z",
        stop_loss=1450.0,
        target=1600.0,
        current_price=1500.0,
        cost_basis=7500.0,
        total_costs_paid=10.0,
        is_open=True,
    )
    portfolio.open_positions[pos.position_id] = pos
    portfolio.cash = 12490.0

    # Bar with Collision: Low touches 1440 (below stop 1450) and High touches 1620 (above target 1600)
    # Conservative rule must choose adverse stop-loss hit!
    closed = portfolio.update_positions_on_bar(
        instrument_id="NSE:INFY:EQ",
        bar_open=1505.0,
        bar_high=1620.0,
        bar_low=1440.0,
        bar_close=1490.0,
        bar_timestamp="2025-01-14T15:30:00Z",
    )
    assert len(closed) == 1
    c_pos = closed[0]
    assert not c_pos.is_open
    assert c_pos.exit_reason == ExitReason.COLLISION_STOP_HIT
    assert c_pos.exit_price == 1450.0
    assert c_pos.realized_pnl < 0  # Loss realized
    assert len(portfolio.open_positions) == 0


def test_position_exit_on_gap_down_below_stop(temp_journal: PaperJournal):
    """Verify gap-down through stop executes at bar open price (gap penalty)."""
    portfolio = PaperPortfolio(
        journal=temp_journal,
        initial_capital=20000.0,
    )

    pos = PaperPosition(
        position_id="POS-GAP-TEST",
        signal_id="SIG-02",
        instrument_id="NSE:RELIANCE:EQ",
        symbol="RELIANCE",
        direction=TradeDirection.LONG,
        quantity=2,
        entry_price=2500.0,
        entry_timestamp="2025-01-13T09:15:00Z",
        stop_loss=2450.0,
        target=2600.0,
        current_price=2500.0,
        cost_basis=5000.0,
        total_costs_paid=8.0,
        is_open=True,
    )
    portfolio.open_positions[pos.position_id] = pos
    portfolio.cash = 14992.0

    # Market gaps down severely overnight: bar_open is 2400 (well below stop 2450)
    closed = portfolio.update_positions_on_bar(
        instrument_id="NSE:RELIANCE:EQ",
        bar_open=2400.0,
        bar_high=2420.0,
        bar_low=2380.0,
        bar_close=2410.0,
        bar_timestamp="2025-01-14T15:30:00Z",
    )
    assert len(closed) == 1
    assert closed[0].exit_reason == ExitReason.GAP_STOP_HIT
    # Must fill at gap open price 2400, not theoretical stop 2450!
    assert closed[0].exit_price == 2400.0


def test_portfolio_state_persistence_across_restart(temp_journal: PaperJournal):
    """Verify that portfolio state (cash, open positions, history) survives restart."""
    portfolio_1 = PaperPortfolio(
        journal=temp_journal,
        initial_capital=10000.0,
    )

    pos = PaperPosition(
        position_id="POS-PERSIST-TEST",
        signal_id="SIG-03",
        instrument_id="NSE:HDFCBANK:EQ",
        symbol="HDFCBANK",
        direction=TradeDirection.LONG,
        quantity=4,
        entry_price=1600.0,
        entry_timestamp="2025-01-13T09:15:00Z",
        stop_loss=1550.0,
        target=1700.0,
        current_price=1620.0,
        cost_basis=6400.0,
        total_costs_paid=12.0,
        unrealized_pnl=80.0,
        realized_pnl=0.0,
        is_open=True,
    )
    temp_journal.record_position(pos)
    snap = portfolio_1.record_snapshot()

    # Simulate application restart: instantiate a brand new PaperPortfolio with same journal
    portfolio_2 = PaperPortfolio(
        journal=temp_journal,
        initial_capital=10000.0,
    )

    assert "POS-PERSIST-TEST" in portfolio_2.open_positions
    restored_pos = portfolio_2.open_positions["POS-PERSIST-TEST"]
    assert restored_pos.symbol == "HDFCBANK"
    assert restored_pos.quantity == 4
    assert portfolio_2.invested_capital == 6400.0
    assert len(portfolio_2.journal.get_snapshots()) >= 1


def test_risk_budget_daily_loss_limit_blocks_new_orders(temp_journal: PaperJournal):
    """Verify that hitting the daily loss limit halts all new paper orders."""
    risk_cfg = RiskBudgetConfig(
        account_equity=10000.0,
        max_daily_risk_pct=3.0,  # 3% = ₹300 max daily loss
    )
    portfolio = PaperPortfolio(
        journal=temp_journal,
        initial_capital=10000.0,
        risk_config=risk_cfg,
    )
    # Simulate a realized daily loss of ₹350 (3.5%)
    portfolio.daily_realized_pnl = -350.0

    sig = SignalRecord(
        signal_id="SIG-TEST-HALT",
        decision_timestamp=datetime.now(timezone.utc),
        latest_candle_timestamp="2025-01-10T15:30:00Z",
        instrument_id="NSE:SBIN:EQ",
        symbol="SBIN",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        horizon_bars=1,
        model_name="SoftmaxLogisticRegression",
        model_version="1.0.0",
        prob_up=0.80,
        prob_down=0.10,
        prob_sideways=0.10,
        predicted_direction=PriceDirection.UP,
        prediction_status=PredictionStatus.ACTIONABLE,
        data_freshness=FreshnessStatus.FRESH,
        action=SignalAction.BUY_CANDIDATE,
        rejection_reasons=[],
        entry_reference_price=800.0,
        proposed_stop_loss=780.0,
        proposed_target=840.0,
        suggested_quantity=5,
        risk_per_trade_inr=100.0,
        estimated_costs=5.0,
        risk_reward_ratio=2.0,
    )

    order = portfolio.process_signal(sig)
    assert order is None  # Blocked by daily risk check!


def test_watchlist_manager_crud_and_persistence(tmp_path: Path):
    """Verify watchlist manager can add, remove, and persist symbols."""
    w_file = tmp_path / "test_watchlist.json"
    mgr = WatchlistManager(file_path=w_file)

    initial = mgr.get_watchlist()
    assert len(initial) >= 5
    assert any(i.symbol == "RELIANCE" for i in initial)

    # Add new symbol
    mgr.add_symbol("WIPRO", exchange=Exchange.NSE, description="Wipro Ltd")
    updated = mgr.get_watchlist()
    assert any(i.symbol == "WIPRO" for i in updated)

    # Remove symbol
    mgr.remove_symbol("WIPRO", exchange=Exchange.NSE)
    final = mgr.get_watchlist()
    assert not any(i.symbol == "WIPRO" for i in final)


def test_paper_trading_reporting(temp_journal: PaperJournal):
    """Verify local daily reporting generates complete metrics and markdown."""
    # Add a signal and a closed trade
    sig = SignalRecord(
        signal_id="SIG-REP-01",
        decision_timestamp=datetime.now(timezone.utc),
        latest_candle_timestamp="2025-01-10T15:30:00Z",
        instrument_id="NSE:TCS:EQ",
        symbol="TCS",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        horizon_bars=3,
        model_name="SoftmaxLogisticRegression",
        model_version="1.0.0",
        prob_up=0.30,
        prob_down=0.30,
        prob_sideways=0.40,
        predicted_direction=PriceDirection.SIDEWAYS,
        prediction_status=PredictionStatus.NO_TRADE,
        data_freshness=FreshnessStatus.FRESH,
        action=SignalAction.NO_TRADE,
        rejection_reasons=["Predicted outcome is SIDEWAYS"],
        entry_reference_price=3000.0,
    )
    temp_journal.record_signal(sig)

    pos = PaperPosition(
        position_id="POS-REP-01",
        signal_id="SIG-REP-01",
        instrument_id="NSE:TCS:EQ",
        symbol="TCS",
        direction=TradeDirection.LONG,
        quantity=2,
        entry_price=3000.0,
        entry_timestamp="2025-01-05T09:15:00Z",
        stop_loss=2900.0,
        target=3200.0,
        current_price=3200.0,
        cost_basis=6000.0,
        total_costs_paid=15.0,
        unrealized_pnl=0.0,
        realized_pnl=385.0,
        is_open=False,
        exit_price=3200.0,
        exit_timestamp="2025-01-10T15:30:00Z",
        exit_reason=ExitReason.TARGET_HIT,
        holding_bars=4,
    )
    temp_journal.record_position(pos)

    report = generate_paper_trading_report(temp_journal, period_label="Test Period")
    assert report["total_signals"] == 1
    assert report["no_trade_signals"] == 1
    assert report["closed_trades"] == 1
    assert report["realized_pnl"] == 385.0
    assert "Paper Trading Research Report" in report["report_markdown"]
