"""Portfolio state manager and individual trade ledger tracking."""

from typing import List, Optional, Dict
from pydantic import BaseModel, Field, ConfigDict
from src.risk.models import TradeDirection, ProductType, CostBreakdown
from src.backtesting.execution import ExitReason


class TradeRecord(BaseModel):
    """Immutable audit record of a completed trade."""
    model_config = ConfigDict(frozen=True)

    trade_id: int
    direction: TradeDirection
    entry_timestamp: str
    entry_price: float
    exit_timestamp: str
    exit_price: float
    quantity: int
    exit_reason: ExitReason
    
    # Financial results
    gross_pnl: float
    costs: CostBreakdown
    net_pnl: float
    return_pct: float
    r_multiple: float
    holding_bars: int


class OpenPosition(BaseModel):
    """State of an ongoing active position in the backtester."""
    model_config = ConfigDict(frozen=True)

    trade_id: int
    direction: TradeDirection
    entry_timestamp: str
    entry_price: float
    stop_loss: float
    target: Optional[float]
    quantity: int
    holding_bars: int = 0
    entry_index: int


class BacktestPortfolio:
    """Manages cash, trade lifecycle, margin, and equity curves."""

    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.equity = initial_capital
        self.open_position: Optional[OpenPosition] = None
        self.trades: List[TradeRecord] = []
        self.equity_curve: List[Dict[str, float]] = []
        self._next_trade_id = 1

    def enter_position(
        self,
        direction: TradeDirection,
        entry_price: float,
        stop_loss: float,
        target: Optional[float],
        quantity: int,
        timestamp_str: str,
        entry_index: int,
    ) -> bool:
        """Open a new position if no position is currently held and cash is sufficient."""
        if self.open_position is not None:
            return False
        if quantity <= 0 or entry_price <= 0:
            return False

        required_val = quantity * entry_price
        if required_val > self.cash:
            return False

        self.cash -= required_val
        self.open_position = OpenPosition(
            trade_id=self._next_trade_id,
            direction=direction,
            entry_timestamp=timestamp_str,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target=target,
            quantity=quantity,
            holding_bars=0,
            entry_index=entry_index,
        )
        self._next_trade_id += 1
        return True

    def close_position(
        self,
        exit_price: float,
        exit_timestamp: str,
        exit_reason: ExitReason,
        cost_breakdown: CostBreakdown,
        holding_bars: int,
    ) -> Optional[TradeRecord]:
        """Liquidate the open position, deduct fees, and record the trade."""
        if self.open_position is None:
            return None

        pos = self.open_position
        notional_entry = pos.entry_price * pos.quantity
        notional_exit = exit_price * pos.quantity

        if pos.direction == TradeDirection.LONG:
            gross_pnl = round(notional_exit - notional_entry, 2)
            price_risk = pos.entry_price - pos.stop_loss
        else:
            gross_pnl = round(notional_entry - notional_exit, 2)
            price_risk = pos.stop_loss - pos.entry_price

        net_pnl = round(gross_pnl - cost_breakdown.total_estimated_costs, 2)
        return_pct = round((net_pnl / notional_entry) * 100.0, 2) if notional_entry > 0 else 0.0

        # R-multiple = (Exit Price - Entry Price) / (Entry Price - Stop Loss Price) for Long
        r_mult = 0.0
        if price_risk > 0:
            if pos.direction == TradeDirection.LONG:
                r_mult = round((exit_price - pos.entry_price) / price_risk, 2)
            else:
                r_mult = round((pos.entry_price - exit_price) / price_risk, 2)

        # Restore capital
        self.cash += (notional_entry + gross_pnl - cost_breakdown.total_estimated_costs)
        self.equity = self.cash

        record = TradeRecord(
            trade_id=pos.trade_id,
            direction=pos.direction,
            entry_timestamp=pos.entry_timestamp,
            entry_price=pos.entry_price,
            exit_timestamp=exit_timestamp,
            exit_price=exit_price,
            quantity=pos.quantity,
            exit_reason=exit_reason,
            gross_pnl=gross_pnl,
            costs=cost_breakdown,
            net_pnl=net_pnl,
            return_pct=return_pct,
            r_multiple=r_mult,
            holding_bars=holding_bars,
        )
        self.trades.append(record)
        self.open_position = None
        return record

    def update_equity(self, current_close: float, timestamp_str: str) -> None:
        """Mark-to-market equity tracker at bar close."""
        if self.open_position is not None:
            pos = self.open_position
            if pos.direction == TradeDirection.LONG:
                unrealized_pnl = (current_close - pos.entry_price) * pos.quantity
            else:
                unrealized_pnl = (pos.entry_price - current_close) * pos.quantity
            self.equity = self.cash + (pos.entry_price * pos.quantity) + unrealized_pnl
        else:
            self.equity = self.cash

        self.equity_curve.append({
            "timestamp": timestamp_str,
            "equity": round(self.equity, 2),
            "cash": round(self.cash, 2),
        })
