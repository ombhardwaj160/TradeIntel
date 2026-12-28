"""Portfolio risk management: daily loss tracking and multi-position concentration limits."""

from typing import List
from pydantic import BaseModel, Field, ConfigDict
from src.risk.models import RiskBudgetConfig


class PortfolioRiskState(BaseModel):
    """Real-time portfolio exposure and daily drawdown tracker."""
    model_config = ConfigDict(frozen=True)

    current_capital: float = Field(..., gt=0)
    starting_day_capital: float = Field(..., gt=0)
    open_positions_count: int = Field(0, ge=0)
    total_open_position_value: float = Field(0.0, ge=0.0)
    total_planned_risk_inr: float = Field(0.0, ge=0.0)
    realized_daily_pnl: float = Field(0.0)
    
    @property
    def daily_loss_pct(self) -> float:
        """Percentage drawdown for the current session."""
        if self.starting_day_capital <= 0:
            return 0.0
        pnl = self.realized_daily_pnl
        if pnl >= 0:
            return 0.0
        return abs(pnl) / self.starting_day_capital * 100.0


def check_portfolio_risk_allowance(
    state: PortfolioRiskState,
    config: RiskBudgetConfig,
    additional_risk_inr: float,
    additional_position_value: float,
    max_simultaneous_positions: int = 5,
) -> tuple[bool, List[str]]:
    """Determine whether a new order complies with daily risk and portfolio limits.
    
    Returns (is_allowed, reasons)
    """
    reasons: List[str] = []

    # 1. Check daily drawdown limit
    if state.daily_loss_pct >= config.max_daily_risk_pct:
        reasons.append(
            f"Daily loss limit breached ({state.daily_loss_pct:.2f}% >= {config.max_daily_risk_pct}%). New entries halted."
        )

    # 2. Check position count limit
    if state.open_positions_count >= max_simultaneous_positions:
        reasons.append(
            f"Maximum simultaneous open positions ({max_simultaneous_positions}) reached."
        )

    # 3. Check portfolio capital capacity
    new_total_val = state.total_open_position_value + additional_position_value
    if new_total_val > state.current_capital:
        reasons.append(
            f"Insufficient portfolio cash. Required: ₹{new_total_val:,.2f}, Available: ₹{state.current_capital:,.2f}"
        )

    # 4. Total portfolio risk cap (e.g. max 3 * risk_pct_per_trade at any one time)
    max_aggregate_risk = (config.max_daily_risk_pct / 100.0) * state.starting_day_capital
    if (state.total_planned_risk_inr + additional_risk_inr) > max_aggregate_risk:
        reasons.append(
            f"Aggregate portfolio open risk exceeds maximum daily risk budget (₹{max_aggregate_risk:,.2f})."
        )

    is_allowed = len(reasons) == 0
    return is_allowed, reasons
