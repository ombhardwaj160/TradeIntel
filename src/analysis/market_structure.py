"""
Causal Market Structure and Swing Point Engine.
Strictly eliminates look-ahead bias: a swing point is only knowable
after the confirmation window has closed. Supports historical replay.
"""

from typing import List, Optional, Tuple, Dict, Any, Union
from datetime import datetime
import pandas as pd
from pydantic import BaseModel, Field


class SwingPoint(BaseModel):
    point_type: str  # "SWING_HIGH" or "SWING_LOW"
    price: float
    candle_timestamp: datetime
    confirmation_timestamp: datetime
    candle_index: int
    confirmation_index: int
    classification: Optional[str] = None  # "HH", "LH", "HL", "LL"


class MarketStructureState(BaseModel):
    as_of_timestamp: datetime
    confirmed_swing_highs: List[SwingPoint] = Field(default_factory=list)
    confirmed_swing_lows: List[SwingPoint] = Field(default_factory=list)
    structure_bias: str = "NEUTRAL"  # "BULLISH", "BEARISH", "NEUTRAL"
    last_break_type: Optional[str] = None  # "BULLISH_BOS", "BEARISH_BOS", None
    recent_swing_high: Optional[float] = None
    recent_swing_low: Optional[float] = None


def find_swing_points(
    df: pd.DataFrame, left_bars: int = 2, right_bars: int = 2
) -> Tuple[List[SwingPoint], List[SwingPoint]]:
    """
    Identifies confirmed swing highs and swing lows.
    A swing at index i is ONLY confirmed and knowable at index i + right_bars.
    """
    if len(df) < left_bars + right_bars + 1:
        return [], []

    highs = df["high"].values
    lows = df["low"].values
    timestamps = pd.to_datetime(df["timestamp"]).tolist()

    swing_highs: List[SwingPoint] = []
    swing_lows: List[SwingPoint] = []

    for i in range(left_bars, len(df) - right_bars):
        curr_high = highs[i]
        curr_low = lows[i]

        # Swing High check: strictly higher than left and right neighbors
        is_swing_high = True
        for offset in range(-left_bars, 0):
            if highs[i + offset] >= curr_high:
                is_swing_high = False
                break
        if is_swing_high:
            for offset in range(1, right_bars + 1):
                if highs[i + offset] >= curr_high:
                    is_swing_high = False
                    break

        if is_swing_high:
            sh = SwingPoint(
                point_type="SWING_HIGH",
                price=float(curr_high),
                candle_timestamp=timestamps[i],
                confirmation_timestamp=timestamps[i + right_bars],
                candle_index=i,
                confirmation_index=i + right_bars,
            )
            # Classify HH / LH relative to previous confirmed swing high
            if swing_highs:
                prev_high = swing_highs[-1].price
                sh.classification = "HH" if sh.price > prev_high else "LH"
            else:
                sh.classification = "HH"
            swing_highs.append(sh)

        # Swing Low check: strictly lower than left and right neighbors
        is_swing_low = True
        for offset in range(-left_bars, 0):
            if lows[i + offset] <= curr_low:
                is_swing_low = False
                break
        if is_swing_low:
            for offset in range(1, right_bars + 1):
                if lows[i + offset] <= curr_low:
                    is_swing_low = False
                    break

        if is_swing_low:
            sl = SwingPoint(
                point_type="SWING_LOW",
                price=float(curr_low),
                candle_timestamp=timestamps[i],
                confirmation_timestamp=timestamps[i + right_bars],
                candle_index=i,
                confirmation_index=i + right_bars,
            )
            # Classify HL / LL relative to previous confirmed swing low
            if swing_lows:
                prev_low = swing_lows[-1].price
                sl.classification = "LL" if sl.price < prev_low else "HL"
            else:
                sl.classification = "LL"
            swing_lows.append(sl)

    return swing_highs, swing_lows


def analyze_market_structure(
    df: pd.DataFrame,
    as_of_timestamp: Optional[Union[str, datetime]] = None,
    left_bars: int = 2,
    right_bars: int = 2,
) -> MarketStructureState:
    """
    Evaluates market structure as of a given timestamp.
    Zero Lookahead: Filters out any swing points whose confirmation_timestamp
    is in the future relative to as_of_timestamp.
    """
    if df.empty:
        return MarketStructureState(as_of_timestamp=datetime.now())

    ts_series = pd.to_datetime(df["timestamp"])
    if as_of_timestamp is not None:
        eval_dt = pd.to_datetime(as_of_timestamp)
        df_eval = df[ts_series <= eval_dt].copy()
    else:
        eval_dt = ts_series.iloc[-1]
        df_eval = df.copy()

    if eval_dt.tzinfo is None:
        eval_dt = eval_dt.tz_localize("UTC")

    all_sh, all_sl = find_swing_points(df_eval, left_bars=left_bars, right_bars=right_bars)

    # Strictly filter swings confirmed ON OR BEFORE eval_dt
    confirmed_sh = [s for s in all_sh if s.confirmation_timestamp <= eval_dt]
    confirmed_sl = [s for s in all_sl if s.confirmation_timestamp <= eval_dt]

    state = MarketStructureState(
        as_of_timestamp=eval_dt.to_pydatetime() if hasattr(eval_dt, "to_pydatetime") else eval_dt,
        confirmed_swing_highs=confirmed_sh,
        confirmed_swing_lows=confirmed_sl,
    )

    if confirmed_sh:
        state.recent_swing_high = confirmed_sh[-1].price
    if confirmed_sl:
        state.recent_swing_low = confirmed_sl[-1].price

    # Determine structural bias
    # If latest swing high is HH and latest swing low is HL -> Bullish structure
    # If latest swing high is LH and latest swing low is LL -> Bearish structure
    if confirmed_sh and confirmed_sl:
        latest_sh_class = confirmed_sh[-1].classification
        latest_sl_class = confirmed_sl[-1].classification

        if latest_sh_class == "HH" and latest_sl_class == "HL":
            state.structure_bias = "BULLISH"
        elif latest_sh_class == "LH" and latest_sl_class == "LL":
            state.structure_bias = "BEARISH"
        elif latest_sh_class == "HH" and latest_sl_class == "LL":
            state.structure_bias = "EXPANDING"
        else:
            state.structure_bias = "SIDEWAYS"

    # Check for Break of Structure (BOS) using recent closed candles
    latest_close = float(df_eval["close"].iloc[-1])
    if state.recent_swing_high and latest_close > state.recent_swing_high:
        state.last_break_type = "BULLISH_BOS"
    elif state.recent_swing_low and latest_close < state.recent_swing_low:
        state.last_break_type = "BEARISH_BOS"

    return state
