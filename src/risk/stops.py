"""Stop-loss calculators based on market structure, ATR volatility, and percentage buffers."""

from typing import List, Optional
from src.risk.models import TradeDirection
from src.analysis.support_resistance import PriceZone


def calculate_atr_stop(
    entry_price: float,
    atr_value: float,
    direction: TradeDirection = TradeDirection.LONG,
    multiplier: float = 1.5,
) -> float:
    """Calculate volatility-adjusted stop-loss based on Average True Range (Wilder ATR).
    
    Parameters
    ----------
    entry_price : float
        Current or planned entry price (>0)
    atr_value : float
        Current ATR value (>0)
    direction : TradeDirection
        LONG or SHORT
    multiplier : float
        ATR multiplier buffer (default 1.5)
        
    Returns
    -------
    float
        Calculated stop-loss price rounded to 2 decimals.
    """
    if entry_price <= 0:
        raise ValueError("Entry price must be positive.")
    if atr_value <= 0:
        raise ValueError("ATR value must be positive.")
    if multiplier <= 0:
        raise ValueError("ATR multiplier must be positive.")

    buffer = atr_value * multiplier
    if direction == TradeDirection.LONG:
        stop = entry_price - buffer
        return max(round(stop, 2), 0.05)
    else:
        stop = entry_price + buffer
        return round(stop, 2)


def calculate_structure_stop(
    entry_price: float,
    confirmed_swings: List[float],
    zones: List[PriceZone],
    direction: TradeDirection = TradeDirection.LONG,
    atr_buffer: float = 0.0,
) -> Optional[float]:
    """Calculate structure-informed stop-loss below confirmed support/swing low or above resistance/swing high.
    
    Ensures stop placement respects price history without look-ahead bias.
    """
    if entry_price <= 0:
        raise ValueError("Entry price must be positive.")

    if direction == TradeDirection.LONG:
        # Stop below nearest confirmed support level or swing low
        candidates: List[float] = [s for s in confirmed_swings if s < entry_price]
        for z in zones:
            if z.upper_price < entry_price:
                candidates.append(z.lower_price)

        if not candidates:
            return None

        nearest_support = max(candidates)
        stop = nearest_support - atr_buffer
        return max(round(stop, 2), 0.05)
    else:
        # Stop above nearest confirmed resistance level or swing high
        candidates: List[float] = [s for s in confirmed_swings if s > entry_price]
        for z in zones:
            if z.lower_price > entry_price:
                candidates.append(z.upper_price)

        if not candidates:
            return None

        nearest_resistance = min(candidates)
        stop = nearest_resistance + atr_buffer
        return round(stop, 2)
