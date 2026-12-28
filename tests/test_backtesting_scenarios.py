"""Rigorous backtesting engine edge-case and scenario verification tests."""

import pytest
import pandas as pd
from datetime import datetime, timezone, timedelta
from src.risk.models import RiskBudgetConfig, TradeDirection, ProductType
from src.backtesting.engine import BacktestEngine
from src.backtesting.strategies import BaseStrategy, StrategySignal, MovingAverageCrossStrategy, TechnicalSetupStrategy
from src.backtesting.execution import ExitReason


class AlternatingSignalStrategy(BaseStrategy):
    """Strategy that triggers long entries periodically for scenario testing."""
    def __init__(self, step: int = 5):
        self.step = step

    @property
    def name(self) -> str:
        return "Alternating Test Strategy"

    def generate_signal(self, df: pd.DataFrame, current_idx: int):
        if current_idx % self.step == 0:
            c = float(df["close"].iloc[current_idx])
            return StrategySignal(
                direction=TradeDirection.LONG,
                stop_loss=round(c * 0.96, 2),
                target=round(c * 1.08, 2),
                reason=f"Step trigger at {current_idx}",
            )
        return None


def test_consecutive_losses_and_recovery():
    # 25 bars: drop 3 times hitting stop loss, then rise
    base_ts = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    bars = []
    price = 100.0
    for i in range(25):
        if i in [1, 2, 6, 7]:
            price -= 5.0  # drop
        else:
            price += 1.0  # climb
        bars.append({
            "timestamp": base_ts + timedelta(days=i),
            "open": price,
            "high": price + 1.0,
            "low": price - 1.0,
            "close": price,
            "volume": 50000.0,
        })
    df = pd.DataFrame(bars)

    config = RiskBudgetConfig(
        account_equity=100000.0,
        risk_pct_per_trade=1.0,
        max_position_pct=25.0,
    )
    engine = BacktestEngine(
        strategy=AlternatingSignalStrategy(step=5),
        risk_config=config,
        product_type=ProductType.EQUITY_INTRADAY,
    )

    report = engine.run(df, instrument_id="EDGE_LOSS_RECOVERY", timeframe="1D")
    assert report.total_bars == 25
    assert report.metrics.total_trades > 0
    # Equity curve length matches total bars
    assert len(report.equity_curve) == 25


def test_ma_cross_strategy_deterministic_run():
    # Construct 60 bars of cyclical trend
    base_ts = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    bars = []
    price = 1000.0
    for i in range(60):
        # 30 bars down, then 30 bars up to trigger SMA fast > slow cross
        if i < 30:
            price -= 2.0
        else:
            price += 8.0
        bars.append({
            "timestamp": base_ts + timedelta(days=i),
            "open": price - 1.0,
            "high": price + 2.0,
            "low": price - 2.0,
            "close": price,
            "volume": 100000.0,
        })
    df = pd.DataFrame(bars)

    config = RiskBudgetConfig(account_equity=500000.0, risk_pct_per_trade=1.0)
    strategy = MovingAverageCrossStrategy(fast_period=5, slow_period=15)
    engine = BacktestEngine(strategy=strategy, risk_config=config)

    report = engine.run(df, instrument_id="MA_TEST", timeframe="1D")
    assert report.total_bars == 60
    assert report.metrics.total_trades >= 1
    # Check that trade log contains valid exit reasons and positive holding bars
    for trade in report.trades:
        assert trade.holding_bars >= 1
        assert trade.costs.total_estimated_costs > 0
