"""
Simulation and execution evaluation engine for Phase 11C experiment.
Implements Indian statutory transaction costs, adverse intra-bar collision, and portfolio mark-to-market.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple


def calculate_statutory_costs(
    trade_value: float,
    is_intraday: bool = False,
    slippage_rate: float = 0.0005,
) -> Dict[str, float]:
    """Calculate realistic Indian equity delivery or intraday costs."""
    brokerage = min(20.0, trade_value * 0.0005)
    stt = (trade_value * 0.00025) if is_intraday else (trade_value * 0.001)
    exchange_txn = trade_value * 0.0000345
    sebi_turnover = trade_value * 0.000001
    stamp_duty = trade_value * 0.00003 if is_intraday else trade_value * 0.00015
    gst = 0.18 * (brokerage + exchange_txn)
    slippage = trade_value * slippage_rate

    total_cost = brokerage + stt + exchange_txn + sebi_turnover + stamp_duty + gst + slippage
    return {
        "brokerage": brokerage,
        "stt": stt,
        "exchange_txn": exchange_txn,
        "sebi_turnover": sebi_turnover,
        "stamp_duty": stamp_duty,
        "gst": gst,
        "slippage": slippage,
        "total_cost": total_cost,
    }


def simulate_trade_path(
    df_bars: pd.DataFrame,
    entry_idx: int,
    target_pct: float = 2.0,
    stop_pct: float = 1.5,
    max_holding_bars: int = 5,
    slippage_rate: float = 0.0005,
    position_size: float = 2500.0,
) -> Dict[str, Any]:
    """
    Simulates entry on bar t+1 OPEN with strict adverse collision handling.
    """
    n = len(df_bars)
    if entry_idx + 1 >= n:
        return {"executed": False, "reason": "NO_FORWARD_DATA"}

    # Entry is on next bar open
    entry_bar = df_bars.iloc[entry_idx + 1]
    entry_price = float(entry_bar["open"])
    
    # Calculate barriers
    target_price = entry_price * (1.0 + (target_pct / 100.0))
    stop_price = entry_price * (1.0 - (stop_pct / 100.0))

    exit_price = None
    exit_idx = None
    exit_reason = None

    # Forward tracking up to max_holding_bars starting from entry_bar
    for forward_step in range(1, max_holding_bars + 1):
        curr_idx = entry_idx + forward_step
        if curr_idx >= n:
            # End of dataset reached
            exit_price = float(df_bars.iloc[-1]["close"])
            exit_idx = n - 1
            exit_reason = "END_OF_DATA"
            break

        bar = df_bars.iloc[curr_idx]
        b_high = float(bar["high"])
        b_low = float(bar["low"])
        b_close = float(bar["close"])

        hit_target = b_high >= target_price
        hit_stop = b_low <= stop_price

        # Adverse Collision Priority: If both hit on same candle, prioritize STOP
        if hit_target and hit_stop:
            exit_price = stop_price
            exit_idx = curr_idx
            exit_reason = "ADVERSE_COLLISION_STOP"
            break
        elif hit_stop:
            exit_price = stop_price
            exit_idx = curr_idx
            exit_reason = "STOP_LOSS"
            break
        elif hit_target:
            exit_price = target_price
            exit_idx = curr_idx
            exit_reason = "TARGET_PROFIT"
            break
        elif forward_step == max_holding_bars:
            # Time exit at close of holding period
            exit_price = b_close
            exit_idx = curr_idx
            exit_reason = "TIME_EXPIRY"
            break

    # Calculate returns and costs
    gross_return_pct = (exit_price - entry_price) / entry_price * 100.0
    entry_costs = calculate_statutory_costs(position_size, is_intraday=False, slippage_rate=slippage_rate)["total_cost"]
    exit_value = position_size * (1.0 + gross_return_pct / 100.0)
    exit_costs = calculate_statutory_costs(exit_value, is_intraday=False, slippage_rate=slippage_rate)["total_cost"]
    
    total_friction = entry_costs + exit_costs
    friction_pct = (total_friction / position_size) * 100.0
    net_return_pct = gross_return_pct - friction_pct
    net_pnl = position_size * (net_return_pct / 100.0)

    return {
        "executed": True,
        "entry_idx": entry_idx + 1,
        "entry_price": entry_price,
        "exit_idx": exit_idx,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "holding_bars": exit_idx - (entry_idx + 1) + 1,
        "gross_return_pct": gross_return_pct,
        "friction_pct": friction_pct,
        "net_return_pct": net_return_pct,
        "net_pnl": net_pnl,
    }
