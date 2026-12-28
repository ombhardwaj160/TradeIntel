"""Target profit calculators based on Risk/Reward multiples and structural resistance/support zones."""

from typing import List, Optional
from src.risk.models import TradeDirection
from src.analysis.support_resistance import PriceZone


def calculate_rr_target(
    entry_price: float,
    stop_loss_price: float,
    direction: TradeDirection = TradeDirection.LONG,
    rr_multiple: float = 2.0,
) -> float:
    """Calculate target price for a specified Risk-to-Reward multiple.
    
    Target = Entry + (RR * |Entry - Stop|) for Long
    Target = Entry - (RR * |Stop - Entry|) for Short
    """
    if entry_price <= 0 or stop_loss_price <= 0:
        raise ValueError("Prices must be positive.")
    if rr_multiple <= 0:
        raise ValueError("RR multiple must be positive.")

    price_risk = abs(entry_price - stop_loss_price)
    if direction == TradeDirection.LONG:
        target = entry_price + (price_risk * rr_multiple)
    else:
        target = entry_price - (price_risk * rr_multiple)
        if target <= 0:
            target = 0.05

    return round(target, 2)


def calculate_structure_target(
    entry_price: float,
    zones: List[PriceZone],
    direction: TradeDirection = TradeDirection.LONG,
) -> Optional[float]:
    """Calculate structural target at next major confirmed support or resistance zone boundary."""
    if entry_price <= 0:
        raise ValueError("Entry price must be positive.")

    if direction == TradeDirection.LONG:
        # Next resistance above entry
        res_zones = [z.lower_price for z in zones if z.lower_price > entry_price]
        if not res_zones:
            return None
        return round(min(res_zones), 2)
    else:
        # Next support below entry
        sup_zones = [z.upper_price for z in zones if z.upper_price < entry_price]
        if not sup_zones:
            return None
        return round(max(sup_zones), 2)
