"""
Target and path outcome generation for price magnitude, target-hitting probabilities, and timing.
Guarantees strict chronological causality and look-ahead prevention.
"""

from enum import Enum
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict


class PathOutcome(str, Enum):
    TARGET_FIRST = "TARGET_FIRST"
    DOWNSIDE_FIRST = "DOWNSIDE_FIRST"
    NEITHER = "NEITHER"


def calculate_forward_returns(
    df: pd.DataFrame,
    horizons: List[int] = [1, 3, 5, 10],
    price_col: str = "close",
) -> pd.DataFrame:
    """Calculate forward percentage returns for multiple forecast horizons.
    
    Formula: R_{t, h} = (Close_{t+h} - Close_t) / Close_t * 100%
    
    Guarantees:
    - The final h rows for horizon h are strictly NaN to prevent look-ahead bias.
    """
    if price_col not in df.columns:
        raise KeyError(f"Price column '{price_col}' not found in DataFrame.")

    prices = df[price_col].astype(float)
    ret_df = pd.DataFrame(index=df.index)

    for h in horizons:
        if h <= 0:
            raise ValueError(f"Horizon must be a positive integer, got {h}")
        future_p = prices.shift(-h)
        ret = (future_p - prices) / prices * 100.0
        # Ensure final h rows are explicitly NaN
        ret.iloc[-h:] = np.nan
        ret_df[f"fwd_ret_{h}d"] = ret

    return ret_df


def evaluate_path_outcomes(
    df: pd.DataFrame,
    target_pct: float,
    downside_pct: float,
    horizon_bars: int = 5,
) -> Tuple[pd.Series, pd.Series]:
    """Evaluate path-dependent multi-barrier outcomes over future horizon_bars.
    
    Parameters
    ----------
    df : pd.DataFrame
        Candle dataframe containing 'open', 'high', 'low', 'close'.
    target_pct : float
        Upside target percentage (e.g. +2.0%).
    downside_pct : float
        Downside threshold percentage (e.g. -1.5%).
    horizon_bars : int
        Maximum forward window to evaluate.
        
    Returns
    -------
    Tuple[pd.Series, pd.Series]
        (path_outcome_series, bars_to_target_series)
        - path_outcome: 'TARGET_FIRST', 'DOWNSIDE_FIRST', or 'NEITHER'
        - bars_to_target: integer 1..horizon_bars if target reached, else np.nan
        
    Adverse Intra-Bar Collision Rule:
    If within the same forward bar, both Target and Downside thresholds are breached,
    the adverse outcome (DOWNSIDE_FIRST) is strictly prioritized.
    """
    n = len(df)
    outcomes = pd.Series(index=df.index, dtype=object)
    bars_to_target = pd.Series(index=df.index, dtype=float)

    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    closes = df["close"].astype(float).values

    for i in range(n):
        # Look-ahead prevention: If fewer than horizon_bars remain, future is unknown
        if i + horizon_bars >= n:
            outcomes.iloc[i] = np.nan
            bars_to_target.iloc[i] = np.nan
            continue

        ref_price = closes[i]
        target_price = ref_price * (1.0 + (target_pct / 100.0))
        downside_price = ref_price * (1.0 - (abs(downside_pct) / 100.0))

        resolved = False
        target_step = None

        for step in range(1, horizon_bars + 1):
            future_idx = i + step
            b_high = highs[future_idx]
            b_low = lows[future_idx]

            hit_target = (b_high >= target_price)
            hit_downside = (b_low <= downside_price)

            if hit_target and hit_downside:
                # ADVERSE COLLISION: Prioritize downside
                outcomes.iloc[i] = PathOutcome.DOWNSIDE_FIRST.value
                resolved = True
                break
            elif hit_downside:
                outcomes.iloc[i] = PathOutcome.DOWNSIDE_FIRST.value
                resolved = True
                break
            elif hit_target:
                outcomes.iloc[i] = PathOutcome.TARGET_FIRST.value
                target_step = step
                resolved = True
                break

        if not resolved:
            outcomes.iloc[i] = PathOutcome.NEITHER.value

        bars_to_target.iloc[i] = float(target_step) if target_step is not None else np.nan

    return outcomes, bars_to_target


def create_binary_target_labels(
    df: pd.DataFrame,
    target_pct: float,
    downside_pct: float,
    horizon_bars: int = 5,
) -> pd.DataFrame:
    """Generate aligned binary indicators for target hit, downside hit, and target-before-downside.
    
    Guarantees:
    - Final horizon_bars rows are strictly np.nan to eliminate look-ahead leakage.
    - Collision priority (DOWNSIDE_FIRST) is strictly enforced for target_first indicator.
    """
    n = len(df)
    labels_df = pd.DataFrame(index=df.index)
    target_hit = np.full(n, np.nan)
    downside_hit = np.full(n, np.nan)
    target_first = np.full(n, np.nan)

    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    closes = df["close"].astype(float).values

    for i in range(n - horizon_bars):
        ref_p = closes[i]
        p_tgt = ref_p * (1.0 + (target_pct / 100.0))
        p_dn = ref_p * (1.0 - (abs(downside_pct) / 100.0))

        w_highs = highs[i + 1 : i + 1 + horizon_bars]
        w_lows = lows[i + 1 : i + 1 + horizon_bars]

        is_tgt = bool(np.any(w_highs >= p_tgt))
        is_dn = bool(np.any(w_lows <= p_dn))

        target_hit[i] = 1.0 if is_tgt else 0.0
        downside_hit[i] = 1.0 if is_dn else 0.0

        # Target before downside path competition with adverse collision priority
        first = 0.0
        for step in range(1, horizon_bars + 1):
            idx = i + step
            bh = highs[idx]
            bl = lows[idx]
            b_tgt = (bh >= p_tgt)
            b_dn = (bl <= p_dn)
            if b_tgt and b_dn:
                first = 0.0
                break
            elif b_dn:
                first = 0.0
                break
            elif b_tgt:
                first = 1.0
                break
        target_first[i] = first

    labels_df["target_hit"] = target_hit
    labels_df["downside_hit"] = downside_hit
    labels_df["target_before_downside"] = target_first
    return labels_df

