"""
Rule-Based Signal and Setup Classification Engine.
Synthesizes trend, market structure, candle geometry, support/resistance, and volume.
Defaults to NO_CLEAR_SETUP when evidence is mixed. No forced predictions.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
from pydantic import BaseModel, Field

from src.analysis.trend import analyze_trend, TrendAnalysisResult
from src.analysis.candles import detect_candle_patterns, CandlePatternMatch
from src.analysis.market_structure import analyze_market_structure, MarketStructureState
from src.analysis.support_resistance import calculate_support_resistance_zones, PriceZone
from src.analysis.volume import analyze_volume, VolumeAnalysisResult


class TechnicalSignalResult(BaseModel):
    evaluation_timestamp: datetime
    instrument_id: str
    timeframe: str
    setup_classification: str
    # "POTENTIAL_BULLISH_SETUP", "POTENTIAL_BEARISH_SETUP", "BREAKOUT_WATCH", "BREAKDOWN_WATCH", "NO_CLEAR_SETUP", "INSUFFICIENT_DATA"
    trend_state: str
    supporting_observations: List[str] = Field(default_factory=list)
    contradicting_observations: List[str] = Field(default_factory=list)
    candle_observations: List[str] = Field(default_factory=list)
    volume_observations: List[str] = Field(default_factory=list)
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    explicit_reason: str


def evaluate_technical_setup(
    df: pd.DataFrame,
    instrument_id: str = "UNKNOWN",
    timeframe: str = "1d",
) -> TechnicalSignalResult:
    """
    Evaluates rule-based technical setup from completed candle data.
    """
    if df.empty or len(df) < 20:
        return TechnicalSignalResult(
            evaluation_timestamp=datetime.now(),
            instrument_id=instrument_id,
            timeframe=timeframe,
            setup_classification="INSUFFICIENT_DATA",
            trend_state="INSUFFICIENT_DATA",
            supporting_observations=[],
            contradicting_observations=["Insufficient candle history (minimum 20 bars required)."],
            explicit_reason="Dataset contains fewer than 20 completed candles.",
        )

    eval_ts = pd.to_datetime(df["timestamp"].iloc[-1]).to_pydatetime()
    curr_close = float(df["close"].iloc[-1])

    # 1. Component analyses
    trend_res = analyze_trend(df)
    patterns = detect_candle_patterns(df.tail(10))  # Recent patterns
    ms_state = analyze_market_structure(df)
    sr_zones = calculate_support_resistance_zones(df)
    vol_res = analyze_volume(df)

    supporting = []
    contradicting = []
    candle_obs = []
    vol_obs = []

    # Extract nearest active support and resistance
    sup_zones = [z for z in sr_zones if z.zone_type == "SUPPORT" and z.status != "BROKEN"]
    res_zones = [z for z in sr_zones if z.zone_type == "RESISTANCE" and z.status != "BROKEN"]

    nearest_sup = sup_zones[0].mid_price if sup_zones else None
    nearest_res = res_zones[0].mid_price if res_zones else None

    # Trend evidence
    if trend_res.trend_state == "BULLISH":
        supporting.append(f"Trend is Bullish ({trend_res.trend_strength} strength, MA positive stack).")
    elif trend_res.trend_state == "BEARISH":
        contradicting.append(f"Trend is Bearish ({trend_res.trend_strength} strength, MA negative stack).")
    else:
        contradicting.append(f"Trend is {trend_res.trend_state} (lack of clear directional alignment).")

    # Volume evidence
    if vol_res.price_volume_confirmation == "CONFIRMED_BULLISH":
        supporting.append(f"Volume confirms upward price action (RVOL: {vol_res.relative_volume:.2f}x).")
        vol_obs.append(vol_res.summary)
    elif vol_res.price_volume_confirmation == "CONFIRMED_BEARISH":
        contradicting.append(f"Volume confirms downward price action (RVOL: {vol_res.relative_volume:.2f}x).")
        vol_obs.append(vol_res.summary)
    elif "DIVERGENCE" in vol_res.price_volume_confirmation:
        contradicting.append(vol_res.summary)
        vol_obs.append(vol_res.summary)
    else:
        vol_obs.append(f"Volume is normal (RVOL: {vol_res.relative_volume:.2f}x).")

    # Candle Pattern evidence from latest 2 bars
    latest_patterns = [p for p in patterns if p.timestamp == eval_ts]
    has_bullish_candle = False
    has_bearish_candle = False

    for p in latest_patterns:
        candle_obs.append(f"{p.pattern_name} ({p.direction}): {p.supporting_evidence}")
        if p.direction == "BULLISH":
            has_bullish_candle = True
            supporting.append(f"Bullish candle pattern detected: {p.pattern_name}.")
        elif p.direction == "BEARISH":
            has_bearish_candle = True
            contradicting.append(f"Bearish candle pattern detected: {p.pattern_name}.")

    # Break of Structure
    is_bullish_bos = ms_state.last_break_type == "BULLISH_BOS"
    is_bearish_bos = ms_state.last_break_type == "BEARISH_BOS"

    if is_bullish_bos:
        supporting.append("Bullish Break of Structure (Close above prior confirmed swing high).")
    if is_bearish_bos:
        contradicting.append("Bearish Break of Structure (Close below prior confirmed swing low).")

    # Proximity to key levels
    dist_to_res = ((nearest_res - curr_close) / curr_close * 100.0) if nearest_res else None
    dist_to_sup = ((curr_close - nearest_sup) / curr_close * 100.0) if nearest_sup else None

    # Decision Matrix
    if is_bullish_bos and vol_res.is_volume_spike:
        classification = "BREAKOUT_WATCH"
        reason = f"Bullish breakout above {ms_state.recent_swing_high} accompanied by volume expansion."
    elif is_bearish_bos and vol_res.is_volume_spike:
        classification = "BREAKDOWN_WATCH"
        reason = f"Bearish breakdown below {ms_state.recent_swing_low} accompanied by volume expansion."
    elif vol_res.is_volume_spike and has_bullish_candle and trend_res.trend_state == "BULLISH":
        classification = "BREAKOUT_WATCH"
        reason = f"Strong bullish candle breakout supported by high volume expansion ({vol_res.relative_volume:.2f}x RVOL)."
    elif vol_res.is_volume_spike and has_bearish_candle and trend_res.trend_state == "BEARISH":
        classification = "BREAKDOWN_WATCH"
        reason = f"Strong bearish candle breakdown supported by high volume expansion ({vol_res.relative_volume:.2f}x RVOL)."
    elif (
        trend_res.trend_state == "BULLISH"
        and has_bullish_candle
        and not has_bearish_candle
        and (dist_to_sup is None or dist_to_sup <= 3.5)
    ):
        classification = "POTENTIAL_BULLISH_SETUP"
        reason = "Bullish trend supported by confirmed bullish candle rejection near support/trend base."
    elif (
        trend_res.trend_state == "BEARISH"
        and has_bearish_candle
        and not has_bullish_candle
        and (dist_to_res is None or dist_to_res <= 3.5)
    ):
        classification = "POTENTIAL_BEARISH_SETUP"
        reason = "Bearish trend supported by confirmed bearish candle rejection near resistance/trend ceiling."
    else:
        classification = "NO_CLEAR_SETUP"
        reason = "Evidence is mixed or neutral; technical conditions do not justify an asymmetric setup."

    return TechnicalSignalResult(
        evaluation_timestamp=eval_ts,
        instrument_id=instrument_id,
        timeframe=timeframe,
        setup_classification=classification,
        trend_state=trend_res.trend_state,
        supporting_observations=supporting,
        contradicting_observations=contradicting,
        candle_observations=candle_obs,
        volume_observations=vol_obs,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        explicit_reason=reason,
    )
