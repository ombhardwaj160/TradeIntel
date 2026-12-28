"""
Trade Boundary, Risk/Reward, and Transaction Cost Engine for Five-Day Opportunities.
Calculates Entry Zones, Stop-Loss, Targets (1.5R and 2.5R), Position Sizing,
and net returns after itemized Indian statutory levies and slippage.
"""

from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from src.risk.models import ProductType, RiskBudgetConfig, TradeDirection
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.position_sizing import calculate_position_size
from src.analysis.indicators import calculate_atr
from src.analysis.support_resistance import calculate_support_resistance_zones


class OpportunityTradeSetup:
    """Contains complete actionable risk/reward trade parameters."""

    def __init__(
        self,
        symbol: str,
        current_price: float,
        entry_low: float,
        entry_high: float,
        stop_loss: float,
        target_1: float,
        target_2: float,
        risk_per_share: float,
        reward_per_share: float,
        risk_reward_ratio: float,
        suggested_quantity: int,
        position_value_inr: float,
        max_loss_inr: float,
        estimated_costs_inr: float,
        gross_return_tgt1_pct: float,
        net_return_tgt1_pct: float,
        expected_holding_days: int = 5,
    ):
        self.symbol = symbol.upper()
        self.current_price = round(current_price, 2)
        self.entry_low = round(entry_low, 2)
        self.entry_high = round(entry_high, 2)
        self.stop_loss = round(stop_loss, 2)
        self.target_1 = round(target_1, 2)
        self.target_2 = round(target_2, 2)
        self.risk_per_share = round(risk_per_share, 2)
        self.reward_per_share = round(reward_per_share, 2)
        self.risk_reward_ratio = round(risk_reward_ratio, 2)
        self.suggested_quantity = suggested_quantity
        self.position_value_inr = round(position_value_inr, 2)
        self.max_loss_inr = round(max_loss_inr, 2)
        self.estimated_costs_inr = round(estimated_costs_inr, 2)
        self.gross_return_tgt1_pct = round(gross_return_tgt1_pct, 2)
        self.net_return_tgt1_pct = round(net_return_tgt1_pct, 2)
        self.expected_holding_days = expected_holding_days

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "current_price": self.current_price,
            "entry_zone": f"₹{self.entry_low:,.2f} – ₹{self.entry_high:,.2f}",
            "stop_loss": self.stop_loss,
            "target_1": self.target_1,
            "target_2": self.target_2,
            "risk_per_share": self.risk_per_share,
            "reward_per_share": self.reward_per_share,
            "risk_reward_ratio": f"{self.risk_reward_ratio:.2f}R",
            "suggested_quantity": self.suggested_quantity,
            "position_value_inr": self.position_value_inr,
            "max_loss_inr": self.max_loss_inr,
            "estimated_costs_inr": self.estimated_costs_inr,
            "gross_return_tgt1_pct": self.gross_return_tgt1_pct,
            "net_return_tgt1_pct": self.net_return_tgt1_pct,
            "expected_holding_days": self.expected_holding_days,
        }


def calculate_opportunity_trade_setup(
    df: pd.DataFrame,
    symbol: str,
    account_capital: float = 100000.0,
    risk_pct_per_trade: float = 1.0,
    max_position_pct: float = 25.0,
) -> OpportunityTradeSetup:
    """Derives structural trade setup, position sizing, and net Indian transaction costs."""
    last_close = float(df["close"].iloc[-1])
    
    # ATR for volatility stop
    atr_series = calculate_atr(df["high"], df["low"], df["close"], period=14)
    atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (last_close * 0.02)
    
    # Support & Resistance levels
    sr_zones = calculate_support_resistance_zones(df)
    supports = [z.mid_price for z in sr_zones if hasattr(z, "zone_type") and z.zone_type == "SUPPORT" and z.mid_price < last_close]
    nearest_sup = max(supports) if supports else (last_close - 1.5 * atr)
    
    # 1. Entry Zone (tight window around current close)
    entry_low = last_close * 0.995
    entry_high = last_close * 1.005
    ref_entry = last_close

    # 2. Stop Loss (structural support or 1.5x ATR, whichever is tighter but non-zero)
    stop_distance_atr = 1.5 * atr
    stop_distance_struct = ref_entry - nearest_sup if (ref_entry - nearest_sup) > 0 else stop_distance_atr
    # Use the most reasonable invalidation distance
    risk_per_share = max(ref_entry * 0.01, min(stop_distance_atr, stop_distance_struct))
    stop_loss = ref_entry - risk_per_share

    # 3. Targets (1.5R and 2.5R)
    target_1 = ref_entry + (1.5 * risk_per_share)
    target_2 = ref_entry + (2.5 * risk_per_share)
    reward_per_share = target_1 - ref_entry
    rr_ratio = reward_per_share / risk_per_share if risk_per_share > 0 else 1.5

    # 4. Position Sizing with Institutional Boundaries
    risk_cfg = RiskBudgetConfig(
        account_equity=account_capital,
        risk_pct_per_trade=risk_pct_per_trade,
        max_position_pct=max_position_pct,
    )
    sizing_res = calculate_position_size(
        entry_price=ref_entry,
        stop_loss_price=stop_loss,
        direction=TradeDirection.LONG,
        config=risk_cfg,
    )
    suggested_qty = sizing_res.quantity
    if suggested_qty < 1:
        suggested_qty = 1  # Minimum 1 share for research evaluation

    position_value = ref_entry * suggested_qty

    # 5. Realistic Indian Transaction Costs
    costs = calculate_indian_transaction_costs(
        entry_price=ref_entry,
        exit_price=target_1,
        quantity=suggested_qty,
        product_type=ProductType.EQUITY_DELIVERY,
    )
    total_costs = costs.total_estimated_costs
    max_loss = (risk_per_share * suggested_qty) + total_costs

    # 6. Returns
    gross_return_pct = ((target_1 - ref_entry) / ref_entry) * 100.0
    gross_profit_inr = (target_1 - ref_entry) * suggested_qty
    net_profit_inr = gross_profit_inr - total_costs
    net_return_pct = (net_profit_inr / position_value) * 100.0 if position_value > 0 else 0.0

    return OpportunityTradeSetup(
        symbol=symbol,
        current_price=ref_entry,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        risk_per_share=risk_per_share,
        reward_per_share=reward_per_share,
        risk_reward_ratio=rr_ratio,
        suggested_quantity=suggested_qty,
        position_value_inr=position_value,
        max_loss_inr=max_loss,
        estimated_costs_inr=total_costs,
        gross_return_tgt1_pct=gross_return_pct,
        net_return_tgt1_pct=net_return_pct,
        expected_holding_days=5,
    )
