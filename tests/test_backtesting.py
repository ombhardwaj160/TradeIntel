"""Unit tests for Phase 4 Backtesting Engine, Execution Rules, and Performance Metrics."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from src.risk.models import RiskBudgetConfig, TradeDirection, ProductType
from src.backtesting.execution import evaluate_bar_exit, ExitReason
from src.backtesting.portfolio import BacktestPortfolio
from src.backtesting.metrics import calculate_performance_metrics
from src.backtesting.strategies import BuyAndHoldStrategy, MovingAverageCrossStrategy, StrategySignal
from src.backtesting.engine import BacktestEngine


def test_next_bar_execution_and_stop_collision_adverse():
    # Test collision rule: if bar high reaches target AND bar low reaches stop, adverse outcome (stop) is hit
    fill = evaluate_bar_exit(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        bar_open=100.0,
        bar_high=112.0,  # breached target
        bar_low=94.0,   # breached stop
        bar_close=105.0,
        timestamp_str="2026-01-01T10:00:00Z",
    )
    assert fill is not None
    assert fill.exit_reason == ExitReason.COLLISION_STOP_HIT
    assert fill.fill_price == 95.0


def test_gap_through_stop_execution():
    # If bar opens below stop loss (gap down), execution occurs at open price, NOT stop price
    fill = evaluate_bar_exit(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        bar_open=92.0,  # Gap down
        bar_high=93.0,
        bar_low=90.0,
        bar_close=91.0,
        timestamp_str="2026-01-01T10:00:00Z",
    )
    assert fill is not None
    assert fill.exit_reason == ExitReason.GAP_STOP_HIT
    assert fill.fill_price == 92.0  # Filled at open (penalty)
    assert fill.is_gap_fill is True


def test_clean_target_hit():
    fill = evaluate_bar_exit(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        bar_open=102.0,
        bar_high=111.0,
        bar_low=98.0,
        bar_close=108.0,
        timestamp_str="2026-01-01T10:00:00Z",
    )
    assert fill is not None
    assert fill.exit_reason == ExitReason.TARGET_HIT
    assert fill.fill_price == 110.0


def test_portfolio_trade_lifecycle_and_accounting():
    portfolio = BacktestPortfolio(initial_capital=100000.0)

    # Open trade
    opened = portfolio.enter_position(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        quantity=100,
        timestamp_str="2026-01-01T09:15:00Z",
        entry_index=0,
    )
    assert opened is True
    assert portfolio.cash == 90000.0  # 100,000 - 10,000

    # Mark to market at 105
    portfolio.update_equity(current_close=105.0, timestamp_str="2026-01-01T09:15:00Z")
    assert portfolio.equity == 100500.0  # 90,000 + 10,000 + 500

    # Cannot double open
    second_open = portfolio.enter_position(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        quantity=50,
        timestamp_str="2026-01-01T09:20:00Z",
        entry_index=1,
    )
    assert second_open is False


def test_metrics_calculation_edge_cases():
    # 0 trades edge case
    empty_metrics = calculate_performance_metrics(100000.0, [], [])
    assert empty_metrics.total_trades == 0
    assert empty_metrics.profit_factor == 0.0
    assert empty_metrics.win_rate_pct == 0.0
    assert empty_metrics.max_drawdown_pct == 0.0


def test_backtest_engine_buy_and_hold_execution():
    # Synthetic trending dataframe
    base_ts = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    data = []
    prices = [100.0, 102.0, 105.0, 108.0, 110.0, 115.0]
    for i, p in enumerate(prices):
        data.append({
            "timestamp": base_ts + timedelta(days=i),
            "open": p - 0.5,
            "high": p + 1.0,
            "low": p - 1.0,
            "close": p,
            "volume": 10000.0,
        })
    df = pd.DataFrame(data)

    config = RiskBudgetConfig(
        account_equity=100000.0,
        risk_pct_per_trade=1.0,
        max_position_pct=50.0,
    )
    strategy = BuyAndHoldStrategy()
    engine = BacktestEngine(strategy=strategy, risk_config=config, product_type=ProductType.EQUITY_INTRADAY)

    report = engine.run(df, instrument_id="SYNTHETIC_TREND", timeframe="1D")

    assert report.total_bars == 6
    assert report.metrics.total_trades == 1
    assert report.trades[0].exit_reason == ExitReason.TIME_EXIT
    assert report.metrics.total_net_pnl > 0  # Profited from 100 to 115
    assert len(report.equity_curve) == 6
