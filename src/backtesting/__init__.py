"""Backtesting engine package exports."""

from src.backtesting.execution import ExitReason, ExecutionFill, evaluate_bar_exit
from src.backtesting.portfolio import TradeRecord, OpenPosition, BacktestPortfolio
from src.backtesting.metrics import PerformanceMetrics, calculate_performance_metrics
from src.backtesting.strategies import (
    BaseStrategy,
    StrategySignal,
    BuyAndHoldStrategy,
    MovingAverageCrossStrategy,
    TechnicalSetupStrategy,
)
from src.backtesting.reports import BacktestReport
from src.backtesting.engine import BacktestEngine

__all__ = [
    "ExitReason",
    "ExecutionFill",
    "evaluate_bar_exit",
    "TradeRecord",
    "OpenPosition",
    "BacktestPortfolio",
    "PerformanceMetrics",
    "calculate_performance_metrics",
    "BaseStrategy",
    "StrategySignal",
    "BuyAndHoldStrategy",
    "MovingAverageCrossStrategy",
    "TechnicalSetupStrategy",
    "BacktestReport",
    "BacktestEngine",
]
