"""Complete backtesting result report schema with JSON serialization."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict
from src.backtesting.portfolio import TradeRecord
from src.backtesting.metrics import PerformanceMetrics


class BacktestReport(BaseModel):
    """Self-contained backtest run report with execution metadata and assumptions."""
    model_config = ConfigDict(frozen=True)

    strategy_name: str
    instrument_id: str
    timeframe: str
    start_date: str
    end_date: str
    total_bars: int
    
    # Financial parameters
    initial_capital: float
    risk_pct_per_trade: float
    slippage_pct: float
    product_type: str
    
    # Audit disclosures
    assumptions: List[str] = Field(
        default_factory=lambda: [
            "Next-Bar Execution: Signals evaluated on bar close execute at the open of the subsequent bar.",
            "Conservative Stop Priority: If both stop and target are breached intra-bar, stop-loss hit is assumed.",
            "Gap Handling: Opening gaps through stop loss are filled at market open price.",
            "Cost Model: Round-trip Indian statutory charges (STT, GST, Stamp Duty, Exchange fees, SEBI, Brokerage).",
            "ANALYSIS ONLY: No live orders or real broker execution."
        ]
    )
    
    metrics: PerformanceMetrics
    trades: List[TradeRecord]
    equity_curve: List[Dict[str, Any]]
