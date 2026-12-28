"""Simulated Paper Trading Portfolio with realistic execution and risk governance."""

import uuid
from typing import List, Optional, Tuple, Dict
from datetime import datetime, timezone
import pandas as pd

from src.risk.models import (
    RiskBudgetConfig,
    TradeDirection,
    ProductType,
    CostBreakdown,
)
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.position_sizing import calculate_position_size
from src.risk.limits import PortfolioRiskState, check_portfolio_risk_allowance
from src.backtesting.execution import evaluate_bar_exit, ExitReason, ExecutionFill
from src.paper_trading.models import (
    SignalRecord,
    SignalAction,
    PaperOrder,
    OrderStatus,
    PaperPosition,
    PortfolioSnapshot,
    PaperIncident,
)
from src.paper_trading.journal import PaperJournal


class PaperPortfolio:
    """Manages virtual capital, order fills, mark-to-market positions, and risk limits."""

    def __init__(
        self,
        journal: PaperJournal,
        initial_capital: float = 10000.0,  # ₹10,000 virtual testing default
        risk_config: Optional[RiskBudgetConfig] = None,
        max_simultaneous_positions: int = 5,
        slippage_pct: float = 0.05,
    ):
        self.journal = journal
        self.initial_capital = float(initial_capital)
        self.risk_config = risk_config or RiskBudgetConfig(
            account_equity=initial_capital,
            risk_pct_per_trade=1.0,
            max_daily_risk_pct=3.0,
            max_position_pct=25.0,
        )
        self.max_simultaneous_positions = max_simultaneous_positions
        self.slippage_pct = slippage_pct

        # Active state (restored or initialized)
        self.cash: float = self.initial_capital
        self.realized_pnl: float = 0.0
        self.daily_realized_pnl: float = 0.0
        self.total_costs_paid: float = 0.0
        self.open_positions: Dict[str, PaperPosition] = {}
        self.pending_orders: Dict[str, PaperOrder] = {}
        self.peak_equity: float = self.initial_capital

        self._restore_from_journal()

    def _restore_from_journal(self) -> None:
        """Restore active state from journal across application restarts."""
        # Restore open positions
        stored_positions = self.journal.get_positions(open_only=True)
        invested = 0.0
        for p in stored_positions:
            self.open_positions[p.position_id] = p
            invested += p.cost_basis

        # Restore pending orders
        stored_orders = self.journal.get_pending_orders()
        for o in stored_orders:
            self.pending_orders[o.order_id] = o

        # Restore cumulative realized PnL and cash from snapshots or trades
        all_trades = self.journal.get_positions(open_only=False)
        realized = sum(t.realized_pnl for t in all_trades if not t.is_open)
        costs = sum(t.total_costs_paid for t in all_trades)
        self.realized_pnl = realized
        self.total_costs_paid = costs

        # Cash = initial_capital + realized_pnl - invested_in_open_positions - open_position_entry_costs
        open_entry_costs = sum(p.total_costs_paid for p in self.open_positions.values())
        self.cash = max(0.0, self.initial_capital + self.realized_pnl - invested - open_entry_costs)

        # Check latest snapshot for peak equity
        snaps = self.journal.get_snapshots()
        if snaps:
            self.peak_equity = max([s.total_equity for s in snaps] + [self.initial_capital])

    @property
    def invested_capital(self) -> float:
        return sum(p.cost_basis for p in self.open_positions.values())

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.open_positions.values())

    @property
    def total_equity(self) -> float:
        return self.cash + self.invested_capital + self.unrealized_pnl

    @property
    def current_drawdown_pct(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        eq = self.total_equity
        if eq >= self.peak_equity:
            self.peak_equity = eq
            return 0.0
        return ((self.peak_equity - eq) / self.peak_equity) * 100.0

    def get_portfolio_risk_state(self) -> PortfolioRiskState:
        """Construct real-time PortfolioRiskState for risk checking."""
        total_risk = 0.0
        for p in self.open_positions.values():
            risk_per_share = max(0.0, p.entry_price - p.stop_loss)
            total_risk += risk_per_share * p.quantity

        return PortfolioRiskState(
            current_capital=self.total_equity,
            starting_day_capital=self.initial_capital,
            open_positions_count=len(self.open_positions),
            total_open_position_value=self.invested_capital,
            total_planned_risk_inr=total_risk,
            realized_daily_pnl=self.daily_realized_pnl,
        )

    def process_signal(self, signal: SignalRecord) -> Optional[PaperOrder]:
        """Convert an eligible BUY_CANDIDATE signal into a PENDING order.
        
        Enforces:
        - Rejection of NO_TRADE or SELL_CANDIDATE (if no position exists).
        - Idempotency (rejects if signal is already ordered or already in position).
        - Risk budget and portfolio capacity limits.
        """
        # 1. Action check
        if signal.action != SignalAction.BUY_CANDIDATE:
            return None

        # 2. Duplicate prevention check
        # Check if we already have an open position for this instrument
        for p in self.open_positions.values():
            if p.instrument_id == signal.instrument_id:
                self.journal.record_incident(
                    PaperIncident(
                        incident_id=f"INC-{uuid.uuid4().hex[:8]}",
                        instrument_id=signal.instrument_id,
                        incident_type="DUPLICATE_POSITION_PREVENTED",
                        message=f"Signal {signal.signal_id} ignored: open position {p.position_id} already exists.",
                    )
                )
                return None

        # Check if a pending order already exists for this instrument
        for o in self.pending_orders.values():
            if o.instrument_id == signal.instrument_id:
                return None

        # 3. Position sizing
        ref_price = signal.entry_reference_price
        stop_price = signal.proposed_stop_loss or (ref_price * 0.98)
        target_price = signal.proposed_target

        try:
            cfg = RiskBudgetConfig(
                account_equity=max(1000.0, self.total_equity),
                risk_pct_per_trade=self.risk_config.risk_pct_per_trade,
                max_daily_risk_pct=self.risk_config.max_daily_risk_pct,
                max_position_pct=self.risk_config.max_position_pct,
                slippage_pct=self.slippage_pct,
            )
            size_result = calculate_position_size(
                entry_price=ref_price,
                stop_loss_price=stop_price,
                config=cfg,
                direction=TradeDirection.LONG,
                target_price=target_price,
                product_type=ProductType.EQUITY_DELIVERY,
            )
        except Exception as e:
            self.journal.record_incident(
                PaperIncident(
                    incident_id=f"INC-{uuid.uuid4().hex[:8]}",
                    instrument_id=signal.instrument_id,
                    incident_type="INVALID_POSITION_SIZE",
                    message=f"Signal {signal.signal_id} rejected: {e}",
                )
            )
            return None

        if size_result.quantity <= 0:
            return None

        qty = size_result.quantity
        order_val = size_result.position_value

        # 4. Check portfolio risk allowance
        state = self.get_portfolio_risk_state()
        allowed, reasons = check_portfolio_risk_allowance(
            state=state,
            config=self.risk_config,
            additional_risk_inr=size_result.planned_risk_inr,
            additional_position_value=order_val,
            max_simultaneous_positions=self.max_simultaneous_positions,
        )

        if not allowed:
            self.journal.record_incident(
                PaperIncident(
                    incident_id=f"INC-{uuid.uuid4().hex[:8]}",
                    instrument_id=signal.instrument_id,
                    incident_type="RISK_LIMIT_BREACHED",
                    message=f"Signal {signal.signal_id} rejected: {'; '.join(reasons)}",
                )
            )
            return None

        # 5. Create PENDING PaperOrder (to be executed on next bar open)
        order = PaperOrder(
            order_id=f"ORD-{uuid.uuid4().hex[:8]}",
            signal_id=signal.signal_id,
            instrument_id=signal.instrument_id,
            symbol=signal.symbol,
            direction=TradeDirection.LONG,
            quantity=qty,
            entry_reference_price=ref_price,
            stop_loss=stop_price,
            target=target_price,
            status=OrderStatus.PENDING,
        )

        self.pending_orders[order.order_id] = order
        self.journal.record_order(order)
        return order

    def execute_next_bar_open(
        self,
        instrument_id: str,
        next_bar_open: float,
        next_bar_timestamp: str,
    ) -> List[PaperPosition]:
        """Fill all pending orders for instrument_id at next_bar_open price with slippage."""
        filled_positions: List[PaperPosition] = []
        orders_to_fill = [o for o in self.pending_orders.values() if o.instrument_id == instrument_id]

        for order in orders_to_fill:
            # Apply execution slippage
            slip_mult = 1.0 + (self.slippage_pct / 100.0) if order.direction == TradeDirection.LONG else 1.0 - (self.slippage_pct / 100.0)
            fill_price = round(next_bar_open * slip_mult, 2)
            cost_basis = round(fill_price * order.quantity, 2)

            # Calculate transaction costs on entry
            costs = calculate_indian_transaction_costs(
                entry_price=fill_price,
                exit_price=fill_price,  # Entry only estimate
                quantity=order.quantity,
                product_type=ProductType.EQUITY_DELIVERY,
            )
            entry_fees = round(costs.total_estimated_costs / 2.0, 2)

            # Check if sufficient cash is available to fund entry
            total_required = cost_basis + entry_fees
            if self.cash < total_required:
                # Reject order due to cash shortfall
                updated_order = PaperOrder(
                    order_id=order.order_id,
                    signal_id=order.signal_id,
                    instrument_id=order.instrument_id,
                    symbol=order.symbol,
                    direction=order.direction,
                    quantity=order.quantity,
                    entry_reference_price=order.entry_reference_price,
                    stop_loss=order.stop_loss,
                    target=order.target,
                    status=OrderStatus.REJECTED,
                    created_at=order.created_at,
                    rejection_reason=f"Insufficient cash for fill (needed ₹{total_required:,.2f}, cash ₹{self.cash:,.2f})",
                )
                self.journal.record_order(updated_order)
                del self.pending_orders[order.order_id]
                continue

            # Update cash balance
            self.cash -= total_required
            self.total_costs_paid += entry_fees

            # Mark order filled
            updated_order = PaperOrder(
                order_id=order.order_id,
                signal_id=order.signal_id,
                instrument_id=order.instrument_id,
                symbol=order.symbol,
                direction=order.direction,
                quantity=order.quantity,
                entry_reference_price=order.entry_reference_price,
                stop_loss=order.stop_loss,
                target=order.target,
                status=OrderStatus.FILLED,
                created_at=order.created_at,
                fill_timestamp=next_bar_timestamp,
                fill_price=fill_price,
                commission_paid=round(entry_fees, 2),
            )
            self.journal.record_order(updated_order)
            del self.pending_orders[order.order_id]

            # Create PaperPosition
            pos = PaperPosition(
                position_id=f"POS-{uuid.uuid4().hex[:8]}",
                signal_id=order.signal_id,
                instrument_id=order.instrument_id,
                symbol=order.symbol,
                direction=order.direction,
                quantity=order.quantity,
                entry_price=fill_price,
                entry_timestamp=next_bar_timestamp,
                stop_loss=order.stop_loss,
                target=order.target,
                current_price=fill_price,
                cost_basis=cost_basis,
                total_costs_paid=round(entry_fees, 2),
                unrealized_pnl=0.0,
                realized_pnl=0.0,
                is_open=True,
                holding_bars=0,
            )
            self.open_positions[pos.position_id] = pos
            self.journal.record_position(pos)
            filled_positions.append(pos)

        return filled_positions

    def update_positions_on_bar(
        self,
        instrument_id: str,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        bar_timestamp: str,
    ) -> List[PaperPosition]:
        """Update open positions for instrument on incoming bar.
        
        Evaluates stops, targets, collision rules, and mark-to-market unrealized P&L.
        """
        closed_positions: List[PaperPosition] = []
        positions_to_evaluate = [p for p in self.open_positions.values() if p.instrument_id == instrument_id]

        for pos in positions_to_evaluate:
            # 1. Check exit rules using existing evaluate_bar_exit
            fill_result: Optional[ExecutionFill] = evaluate_bar_exit(
                direction=pos.direction,
                entry_price=pos.entry_price,
                stop_loss=pos.stop_loss,
                target=pos.target,
                bar_open=bar_open,
                bar_high=bar_high,
                bar_low=bar_low,
                bar_close=bar_close,
                timestamp_str=bar_timestamp,
            )

            if fill_result is not None:
                # Position is exited during this bar!
                exit_price = fill_result.fill_price
                exit_gross = (exit_price - pos.entry_price) * pos.quantity if pos.direction == TradeDirection.LONG else (pos.entry_price - exit_price) * pos.quantity

                # Compute full round-trip Indian transaction costs
                costs = calculate_indian_transaction_costs(
                    entry_price=pos.entry_price,
                    exit_price=exit_price,
                    quantity=pos.quantity,
                    product_type=ProductType.EQUITY_DELIVERY,
                )
                total_fees = round(costs.total_estimated_costs, 2)
                exit_fees = max(0.0, round(total_fees - pos.total_costs_paid, 2))  # Incremental exit fees
                net_pnl = round(exit_gross - total_fees, 2)

                # Return principal and net PnL back to cash
                proceeds = (exit_price * pos.quantity) - exit_fees
                self.cash += proceeds
                self.realized_pnl += net_pnl
                self.daily_realized_pnl += net_pnl
                self.total_costs_paid += exit_fees

                closed_pos = PaperPosition(
                    position_id=pos.position_id,
                    signal_id=pos.signal_id,
                    instrument_id=pos.instrument_id,
                    symbol=pos.symbol,
                    direction=pos.direction,
                    quantity=pos.quantity,
                    entry_price=pos.entry_price,
                    entry_timestamp=pos.entry_timestamp,
                    stop_loss=pos.stop_loss,
                    target=pos.target,
                    current_price=exit_price,
                    cost_basis=pos.cost_basis,
                    total_costs_paid=round(total_fees, 2),
                    unrealized_pnl=0.0,
                    realized_pnl=net_pnl,
                    is_open=False,
                    exit_price=exit_price,
                    exit_timestamp=bar_timestamp,
                    exit_reason=fill_result.exit_reason,
                    holding_bars=pos.holding_bars + 1,
                )
                self.journal.record_position(closed_pos)
                del self.open_positions[pos.position_id]
                closed_positions.append(closed_pos)

            else:
                # Position remains open; update mark-to-market using bar_close
                unrealized = round((bar_close - pos.entry_price) * pos.quantity, 2) if pos.direction == TradeDirection.LONG else round((pos.entry_price - bar_close) * pos.quantity, 2)
                updated_pos = PaperPosition(
                    position_id=pos.position_id,
                    signal_id=pos.signal_id,
                    instrument_id=pos.instrument_id,
                    symbol=pos.symbol,
                    direction=pos.direction,
                    quantity=pos.quantity,
                    entry_price=pos.entry_price,
                    entry_timestamp=pos.entry_timestamp,
                    stop_loss=pos.stop_loss,
                    target=pos.target,
                    current_price=bar_close,
                    cost_basis=pos.cost_basis,
                    total_costs_paid=pos.total_costs_paid,
                    unrealized_pnl=unrealized,
                    realized_pnl=0.0,
                    is_open=True,
                    holding_bars=pos.holding_bars + 1,
                )
                self.open_positions[pos.position_id] = updated_pos
                self.journal.record_position(updated_pos)

        return closed_positions

    def record_snapshot(self) -> PortfolioSnapshot:
        """Create and save a point-in-time portfolio equity snapshot."""
        snap = PortfolioSnapshot(
            snapshot_id=f"SNP-{uuid.uuid4().hex[:8]}",
            timestamp=datetime.now(timezone.utc),
            virtual_capital=self.initial_capital,
            cash_balance=round(self.cash, 2),
            invested_capital=round(self.invested_capital, 2),
            unrealized_pnl=round(self.unrealized_pnl, 2),
            realized_pnl=round(self.realized_pnl, 2),
            total_equity=round(self.total_equity, 2),
            total_costs_paid=round(self.total_costs_paid, 2),
            current_drawdown_pct=round(self.current_drawdown_pct, 2),
            open_positions_count=len(self.open_positions),
        )
        self.journal.record_snapshot(snap)
        return snap
