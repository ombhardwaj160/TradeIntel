"""Performance metrics calculation for backtest trade logs and equity curves."""

import math
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict
from src.backtesting.portfolio import TradeRecord


class PerformanceMetrics(BaseModel):
    """Statistical summary of backtest execution results."""
    model_config = ConfigDict(frozen=True)

    initial_capital: float
    ending_capital: float
    total_net_pnl: float
    total_return_pct: float
    
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    win_rate_pct: float
    
    # P&L specifics
    gross_profit: float
    gross_loss: float
    profit_factor: float
    average_trade_pnl: float
    average_win_pnl: float
    average_loss_pnl: float
    win_loss_payoff_ratio: float
    expectancy_inr: float
    
    # Risk and Drawdowns
    max_drawdown_inr: float
    max_drawdown_pct: float
    total_costs_paid: float
    
    # Durations and R-multiples
    average_holding_bars: float
    average_r_multiple: float
    best_trade_pnl: float
    worst_trade_pnl: float


def calculate_performance_metrics(
    initial_capital: float,
    trades: List[TradeRecord],
    equity_curve: List[Dict[str, float]],
) -> PerformanceMetrics:
    """Compute rigorous quantitative metrics with edge-case protection (0 trades, all wins, all losses)."""
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    ending_capital = equity_curve[-1]["equity"] if equity_curve else initial_capital
    total_net_pnl = round(ending_capital - initial_capital, 2)
    total_return_pct = round((total_net_pnl / initial_capital) * 100.0, 2)

    total_trades = len(trades)
    if total_trades == 0:
        return PerformanceMetrics(
            initial_capital=initial_capital,
            ending_capital=ending_capital,
            total_net_pnl=0.0,
            total_return_pct=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            breakeven_trades=0,
            win_rate_pct=0.0,
            gross_profit=0.0,
            gross_loss=0.0,
            profit_factor=0.0,
            average_trade_pnl=0.0,
            average_win_pnl=0.0,
            average_loss_pnl=0.0,
            win_loss_payoff_ratio=0.0,
            expectancy_inr=0.0,
            max_drawdown_inr=0.0,
            max_drawdown_pct=0.0,
            total_costs_paid=0.0,
            average_holding_bars=0.0,
            average_r_multiple=0.0,
            best_trade_pnl=0.0,
            worst_trade_pnl=0.0,
        )

    winning = [t for t in trades if t.net_pnl > 0]
    losing = [t for t in trades if t.net_pnl < 0]
    breakeven = [t for t in trades if t.net_pnl == 0]

    win_count = len(winning)
    loss_count = len(losing)
    be_count = len(breakeven)

    win_rate = round((win_count / total_trades) * 100.0, 2)

    gross_profit = round(sum(t.net_pnl for t in winning), 2)
    gross_loss = round(abs(sum(t.net_pnl for t in losing)), 2)

    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 999.0  # Inf representation
    else:
        profit_factor = 0.0

    avg_trade = round(sum(t.net_pnl for t in trades) / total_trades, 2)
    avg_win = round(gross_profit / win_count, 2) if win_count > 0 else 0.0
    avg_loss = round(gross_loss / loss_count, 2) if loss_count > 0 else 0.0

    payoff = round(avg_win / avg_loss, 2) if avg_loss > 0 else (999.0 if avg_win > 0 else 0.0)

    # Expectancy = (Win% * AvgWin) - (Loss% * AvgLoss)
    p_win = win_count / total_trades
    p_loss = loss_count / total_trades
    expectancy = round((p_win * avg_win) - (p_loss * avg_loss), 2)

    total_costs = round(sum(t.costs.total_estimated_costs for t in trades), 2)
    avg_bars = round(sum(t.holding_bars for t in trades) / total_trades, 1)
    avg_r = round(sum(t.r_multiple for t in trades) / total_trades, 2)

    best_pnl = max(t.net_pnl for t in trades)
    worst_pnl = min(t.net_pnl for t in trades)

    # Max Drawdown calculation from equity curve
    peak = initial_capital
    max_dd_inr = 0.0
    max_dd_pct = 0.0

    for pt in equity_curve:
        eq = pt["equity"]
        if eq > peak:
            peak = eq
        dd_inr = peak - eq
        dd_pct = (dd_inr / peak * 100.0) if peak > 0 else 0.0
        if dd_inr > max_dd_inr:
            max_dd_inr = dd_inr
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    return PerformanceMetrics(
        initial_capital=initial_capital,
        ending_capital=ending_capital,
        total_net_pnl=total_net_pnl,
        total_return_pct=total_return_pct,
        total_trades=total_trades,
        winning_trades=win_count,
        losing_trades=loss_count,
        breakeven_trades=be_count,
        win_rate_pct=win_rate,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        profit_factor=profit_factor,
        average_trade_pnl=avg_trade,
        average_win_pnl=avg_win,
        average_loss_pnl=avg_loss,
        win_loss_payoff_ratio=payoff,
        expectancy_inr=expectancy,
        max_drawdown_inr=round(max_dd_inr, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        total_costs_paid=total_costs,
        average_holding_bars=avg_bars,
        average_r_multiple=avg_r,
        best_trade_pnl=best_pnl,
        worst_trade_pnl=worst_pnl,
    )
