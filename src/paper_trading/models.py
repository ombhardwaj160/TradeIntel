"""Pydantic schemas for the Paper Trading and Signal Monitoring system."""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict

from src.data.schemas import Timeframe, Exchange
from src.risk.models import TradeDirection
from src.backtesting.execution import ExitReason
from src.ml.prediction import PredictionStatus
from src.ml.targets import PriceDirection
from src.paper_trading.market_session import FreshnessStatus


class SignalAction(str, Enum):
    BUY_CANDIDATE = "BUY_CANDIDATE"
    SELL_CANDIDATE = "SELL_CANDIDATE"
    NO_TRADE = "NO_TRADE"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class SignalRecord(BaseModel):
    """Explainable trading signal with complete provenance and risk context."""
    model_config = ConfigDict(frozen=True)

    signal_id: str
    decision_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latest_candle_timestamp: str
    instrument_id: str
    symbol: str
    exchange: Exchange
    timeframe: Timeframe
    horizon_bars: int

    # Model provenance
    model_name: str
    model_version: str
    dataset_manifest_id: Optional[str] = None
    is_experimental: bool = False

    # Predictions & Probabilities
    prob_up: float
    prob_down: float
    prob_sideways: float
    predicted_direction: PriceDirection
    prediction_status: PredictionStatus
    data_freshness: FreshnessStatus
    is_synthetic: bool = False

    # Technical & Risk Context
    action: SignalAction
    rejection_reasons: List[str] = Field(default_factory=list)
    entry_reference_price: float
    proposed_stop_loss: Optional[float] = None
    proposed_target: Optional[float] = None
    suggested_quantity: int = 0
    risk_per_trade_inr: float = 0.0
    estimated_costs: float = 0.0
    risk_reward_ratio: float = 0.0

    # Technical Context Indicators
    trend_regime: str = "NEUTRAL"
    rsi_14: Optional[float] = None
    atr_14: Optional[float] = None
    support_zone: Optional[float] = None
    resistance_zone: Optional[float] = None


class PaperOrder(BaseModel):
    """Simulated order generated from an accepted signal awaiting next-bar fill."""
    model_config = ConfigDict(frozen=True)

    order_id: str
    signal_id: str
    instrument_id: str
    symbol: str
    direction: TradeDirection
    quantity: int
    entry_reference_price: float
    stop_loss: float
    target: Optional[float]
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fill_timestamp: Optional[str] = None
    fill_price: Optional[float] = None
    commission_paid: float = 0.0
    rejection_reason: Optional[str] = None


class PaperPosition(BaseModel):
    """Simulated trading position with mark-to-market accounting."""
    model_config = ConfigDict(frozen=True)

    position_id: str
    signal_id: str
    instrument_id: str
    symbol: str
    direction: TradeDirection
    quantity: int
    entry_price: float
    entry_timestamp: str
    stop_loss: float
    target: Optional[float]
    current_price: float
    cost_basis: float
    total_costs_paid: float
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    is_open: bool = True
    exit_price: Optional[float] = None
    exit_timestamp: Optional[str] = None
    exit_reason: Optional[ExitReason] = None
    holding_bars: int = 0


class PortfolioSnapshot(BaseModel):
    """Point-in-time virtual portfolio snapshot."""
    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    virtual_capital: float
    cash_balance: float
    invested_capital: float
    unrealized_pnl: float
    realized_pnl: float
    total_equity: float
    total_costs_paid: float
    current_drawdown_pct: float
    open_positions_count: int


class PaperIncident(BaseModel):
    """Audit log for data-quality or execution anomalies."""
    model_config = ConfigDict(frozen=True)

    incident_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    instrument_id: str
    incident_type: str
    message: str
