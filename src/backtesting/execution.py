"""Historical trade execution simulator with realistic execution assumptions.

Rules:
1. Next-Bar Execution: Signals formed on close of bar t execute at bar t+1 OPEN.
2. Stop/Target Collision: When both stop-loss and profit target are breached within the same bar,
   the model assumes the adverse outcome first (Stop-loss hit first) to prevent optimistic bias.
3. Gap Handling: If bar t+1 opens beyond the stop-loss price (gap against position), execution
   occurs at the bar OPEN price (slippage / gap penalty), NOT at the theoretical stop price.
4. Intrabar Touch: If high >= target and low > stop, target is filled at target_price.
   If low <= stop and high < target, stop is filled at stop_loss_price.
"""

from enum import Enum
from typing import Optional, Tuple
from pydantic import BaseModel, ConfigDict
from src.risk.models import TradeDirection


class ExitReason(str, Enum):
    TARGET_HIT = "TARGET_HIT"
    STOP_LOSS_HIT = "STOP_LOSS_HIT"
    GAP_STOP_HIT = "GAP_STOP_HIT"
    COLLISION_STOP_HIT = "COLLISION_STOP_HIT"
    TIME_EXIT = "TIME_EXIT"
    SIGNAL_EXIT = "SIGNAL_EXIT"
    MANUAL = "MANUAL"


class ExecutionFill(BaseModel):
    """Result of an order execution fill."""
    model_config = ConfigDict(frozen=True)

    fill_price: float
    fill_timestamp: str
    is_gap_fill: bool = False
    exit_reason: Optional[ExitReason] = None


def evaluate_bar_exit(
    direction: TradeDirection,
    entry_price: float,
    stop_loss: float,
    target: Optional[float],
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    timestamp_str: str,
) -> Optional[ExecutionFill]:
    """Evaluate whether an open position was exited during the candle.
    
    Adheres strictly to the adverse collision rule and gap-through-stop protection.
    """
    if direction == TradeDirection.LONG:
        # Case 1: Gap down below stop loss at market open
        if bar_open <= stop_loss:
            return ExecutionFill(
                fill_price=bar_open,
                fill_timestamp=timestamp_str,
                is_gap_fill=True,
                exit_reason=ExitReason.GAP_STOP_HIT,
            )

        # Check if stop breached during bar
        stop_breached = bar_low <= stop_loss
        target_breached = (target is not None) and (bar_high >= target)

        # Case 2: Collision - both stop and target touched on same bar
        if stop_breached and target_breached:
            # Conservative rule: adverse outcome
            return ExecutionFill(
                fill_price=stop_loss,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.COLLISION_STOP_HIT,
            )

        # Case 3: Stop loss hit
        if stop_breached:
            return ExecutionFill(
                fill_price=stop_loss,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.STOP_LOSS_HIT,
            )

        # Case 4: Target hit
        if target_breached and target is not None:
            return ExecutionFill(
                fill_price=target,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.TARGET_HIT,
            )

    else:  # SHORT
        # Case 1: Gap up above stop loss at market open
        if bar_open >= stop_loss:
            return ExecutionFill(
                fill_price=bar_open,
                fill_timestamp=timestamp_str,
                is_gap_fill=True,
                exit_reason=ExitReason.GAP_STOP_HIT,
            )

        stop_breached = bar_high >= stop_loss
        target_breached = (target is not None) and (bar_low <= target)

        # Case 2: Collision
        if stop_breached and target_breached:
            return ExecutionFill(
                fill_price=stop_loss,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.COLLISION_STOP_HIT,
            )

        # Case 3: Stop hit
        if stop_breached:
            return ExecutionFill(
                fill_price=stop_loss,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.STOP_LOSS_HIT,
            )

        # Case 4: Target hit
        if target_breached and target is not None:
            return ExecutionFill(
                fill_price=target,
                fill_timestamp=timestamp_str,
                is_gap_fill=False,
                exit_reason=ExitReason.TARGET_HIT,
            )

    return None
