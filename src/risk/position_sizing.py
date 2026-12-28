"""Position sizing engine with strict capital preservation, portfolio limits, and lot constraints."""

import math
from typing import List, Optional
from src.risk.models import (
    RiskBudgetConfig,
    PositionSizeResult,
    TradeDirection,
    ProductType,
)
from src.risk.costs import calculate_indian_transaction_costs


def calculate_position_size(
    entry_price: float,
    stop_loss_price: float,
    config: RiskBudgetConfig,
    direction: TradeDirection = TradeDirection.LONG,
    target_price: Optional[float] = None,
    product_type: ProductType = ProductType.EQUITY_INTRADAY,
) -> PositionSizeResult:
    """Calculate mathematically sound, risk-budgeted position size with boundary validation.
    
    Parameters
    ----------
    entry_price : float
        Planned execution price (>0)
    stop_loss_price : float
        Invalidation level (>0, must be < entry for LONG, > entry for SHORT)
    config : RiskBudgetConfig
        Account equity, risk %, max position constraints
    direction : TradeDirection
        LONG or SHORT
    target_price : float, optional
        Profit target level
    product_type : ProductType
        Segment for cost modeling

    Returns
    -------
    PositionSizeResult
        Immutable result with raw and constrained quantities, cost analysis, and safety warnings.
    """
    warnings: List[str] = []

    # 1. Input sanity and boundary validation
    if entry_price <= 0:
        raise ValueError(f"Entry price must be positive, got {entry_price}")
    if stop_loss_price <= 0:
        raise ValueError(f"Stop-loss price must be positive, got {stop_loss_price}")

    if direction == TradeDirection.LONG:
        if stop_loss_price >= entry_price:
            raise ValueError(
                f"For LONG setups, stop-loss ({stop_loss_price}) must be strictly below entry price ({entry_price})"
            )
        price_risk_per_unit = round(entry_price - stop_loss_price, 4)
    else:
        if stop_loss_price <= entry_price:
            raise ValueError(
                f"For SHORT setups, stop-loss ({stop_loss_price}) must be strictly above entry price ({entry_price})"
            )
        price_risk_per_unit = round(stop_loss_price - entry_price, 4)

    # Risk-to-reward ratio calculation
    rr_ratio: Optional[float] = None
    if target_price is not None and target_price > 0:
        if direction == TradeDirection.LONG:
            reward = target_price - entry_price
        else:
            reward = entry_price - target_price

        if reward <= 0:
            warnings.append(
                f"Target price ({target_price}) yields zero or negative reward for {direction.value} setup."
            )
            rr_ratio = 0.0
        else:
            rr_ratio = round(reward / price_risk_per_unit, 2)
            if rr_ratio < 1.0:
                warnings.append(f"Unfavourable Risk:Reward ratio ({rr_ratio}R < 1.0R).")

    # 2. Risk Budget Calculation
    risk_budget_inr = (config.risk_pct_per_trade / 100.0) * config.account_equity

    # Theoretical unconstrained quantity
    raw_quantity = risk_budget_inr / price_risk_per_unit

    # 3. Capital and Concentration Constraints
    max_position_capital = (config.max_position_pct / 100.0) * config.account_equity
    max_qty_by_capital = max_position_capital / entry_price

    # Constrained integer quantity
    is_constrained = False
    tentative_qty = raw_quantity

    if tentative_qty > max_qty_by_capital:
        tentative_qty = max_qty_by_capital
        is_constrained = True
        warnings.append(
            f"Position size capped by max concentration limit ({config.max_position_pct}% of equity = ₹{max_position_capital:,.2f})."
        )

    # Lot size alignment (floor to integer multiple of lot_size)
    lot = config.lot_size
    num_lots = math.floor(tentative_qty / lot)
    final_qty = int(num_lots * lot)

    if final_qty <= 0:
        warnings.append(
            f"Risk budget (₹{risk_budget_inr:,.2f}) is insufficient to purchase a minimum lot ({lot} units) with stop distance ₹{price_risk_per_unit:,.2f}."
        )
        final_qty = 0

    # 4. Financial risk and cost calculation
    pos_value = round(final_qty * entry_price, 2)
    planned_price_risk = round(final_qty * price_risk_per_unit, 2)

    # Estimate transaction costs assuming exit occurs at stop loss (conservative worst-case)
    costs = calculate_indian_transaction_costs(
        entry_price=entry_price,
        exit_price=stop_loss_price,
        quantity=final_qty,
        product_type=product_type,
        slippage_pct=config.slippage_pct,
    )

    total_risk = round(planned_price_risk + costs.total_estimated_costs, 2)
    actual_risk_pct = round((total_risk / config.account_equity) * 100.0, 3)

    if actual_risk_pct > config.risk_pct_per_trade * 1.25 and final_qty > 0:
        warnings.append(
            f"Total risk including fees ({actual_risk_pct:.2f}%) noticeably exceeds nominal risk target ({config.risk_pct_per_trade}%)."
        )

    return PositionSizeResult(
        direction=direction,
        entry_price=entry_price,
        stop_loss_price=stop_loss_price,
        target_price=target_price,
        price_risk_per_unit=price_risk_per_unit,
        raw_quantity=round(raw_quantity, 2),
        quantity=final_qty,
        position_value=pos_value,
        planned_risk_inr=planned_price_risk,
        cost_breakdown=costs,
        total_risk_inr=total_risk,
        actual_risk_pct_of_equity=actual_risk_pct,
        risk_reward_ratio=rr_ratio,
        is_constrained_by_capital=is_constrained,
        warnings=warnings,
    )
