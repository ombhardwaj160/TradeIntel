"""Data models and schemas for risk management, position sizing, and cost estimation."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class TradeDirection(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class ProductType(str, Enum):
    EQUITY_DELIVERY = "EQUITY_DELIVERY"
    EQUITY_INTRADAY = "EQUITY_INTRADAY"
    FUTURES = "FUTURES"
    OPTIONS = "OPTIONS"


class CostBreakdown(BaseModel):
    """Detailed fee breakdown for Indian market transactions."""
    model_config = ConfigDict(frozen=True)

    brokerage: float = Field(0.0, description="Brokerage commission (entry + exit)")
    stt_ctt: float = Field(0.0, description="Securities/Commodities Transaction Tax")
    exchange_turnover_charges: float = Field(0.0, description="Exchange turnover fees")
    gst: float = Field(0.0, description="GST (18% on brokerage + turnover fees)")
    sebi_charges: float = Field(0.0, description="SEBI regulatory turnover fee")
    stamp_duty: float = Field(0.0, description="State stamp duty (on buy side)")
    estimated_slippage: float = Field(0.0, description="Estimated market impact / slippage loss")
    total_estimated_costs: float = Field(0.0, description="Sum of all fees, taxes, and slippage")


class RiskBudgetConfig(BaseModel):
    """Configurable account risk and capital limits."""
    model_config = ConfigDict(frozen=True)

    account_equity: float = Field(..., gt=0, description="Total account equity in INR")
    risk_pct_per_trade: float = Field(1.0, gt=0, le=10.0, description="Risk budget % of account equity per trade (e.g. 1.0 = 1%)")
    max_position_pct: float = Field(25.0, gt=0, le=100.0, description="Maximum capital allocation % for a single position")
    max_daily_risk_pct: float = Field(3.0, gt=0, le=20.0, description="Maximum total daily risk limit % across portfolio")
    slippage_pct: float = Field(0.05, ge=0.0, description="Assumed slippage % per execution (default 0.05%)")
    lot_size: int = Field(1, ge=1, description="Minimum lot size (1 for cash equity, >=1 for F&O)")


class PositionSizeResult(BaseModel):
    """Immutable result of a risk-budgeted position sizing calculation."""
    model_config = ConfigDict(frozen=True)

    direction: TradeDirection
    entry_price: float
    stop_loss_price: float
    target_price: Optional[float] = None
    
    # Per-share calculations
    price_risk_per_unit: float = Field(..., description="Absolute price distance to stop loss per unit")
    
    # Sizing
    raw_quantity: float = Field(..., description="Unrounded theoretical quantity based on risk budget alone")
    quantity: int = Field(..., description="Final integer quantity constrained by lots and capital")
    
    # Capital and risk metrics
    position_value: float = Field(..., description="Total capital required for the position (quantity * entry)")
    planned_risk_inr: float = Field(..., description="Total price risk amount in INR (quantity * price_risk_per_unit)")
    cost_breakdown: CostBreakdown = Field(..., description="Detailed cost and tax breakdown")
    total_risk_inr: float = Field(..., description="Total risk including price risk and transaction costs")
    actual_risk_pct_of_equity: float = Field(..., description="Effective % of account equity risked")
    
    # Risk-to-reward
    risk_reward_ratio: Optional[float] = Field(None, description="Target distance / Stop distance")
    
    # Audit disclosures
    is_constrained_by_capital: bool = Field(False, description="True if position was capped by max position limit")
    warnings: List[str] = Field(default_factory=list, description="Cautions, margin, or risk warnings")
