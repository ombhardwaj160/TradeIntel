"""
Multi-Factor Trend Analysis Engine.
Combines moving average relationships, slopes, swing structure, and ADX directional strength.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.analysis.indicators import (
    calculate_sma,
    calculate_ema,
    calculate_adx,
    calculate_atr,
)
from src.analysis.market_structure import analyze_market_structure, MarketStructureState


class TrendAnalysisResult(BaseModel):
    trend_state: str  # "BULLISH", "BEARISH", "SIDEWAYS", "MIXED", "INSUFFICIENT_DATA"
    trend_strength: str  # "STRONG", "MODERATE", "WEAK"
    adx_value: Optional[float] = None
    directional_bias: str = "NEUTRAL"
    ma_alignment: str = "MIXED"  # "BULLISH_STACK", "BEARISH_STACK", "MIXED"
    market_structure_bias: str = "NEUTRAL"
    primary_reasons: List[str] = Field(default_factory=list)
    factor_scores: Dict[str, Any] = Field(default_factory=dict)


def analyze_trend(df: pd.DataFrame) -> TrendAnalysisResult:
    """
    Evaluates multi-factor market trend from closed candle history.
    """
    if df.empty or len(df) < 20:
        return TrendAnalysisResult(
            trend_state="INSUFFICIENT_DATA",
            trend_strength="WEAK",
            primary_reasons=["Requires at least 20 closed candles to assess trend."],
        )

    c = df["close"]
    h = df["high"]
    l = df["low"]
    curr_close = float(c.iloc[-1])

    # 1. Moving Averages
    sma20 = calculate_sma(c, 20)
    sma50 = calculate_sma(c, 50) if len(df) >= 50 else pd.Series(np.nan, index=c.index)
    ema9 = calculate_ema(c, 9)
    ema21 = calculate_ema(c, 21)

    curr_sma20 = float(sma20.iloc[-1])
    curr_ema9 = float(ema9.iloc[-1])
    curr_ema21 = float(ema21.iloc[-1])
    curr_sma50 = float(sma50.iloc[-1]) if not np.isnan(sma50.iloc[-1]) else None

    # MA Alignment
    reasons = []
    bullish_ma_votes = 0
    bearish_ma_votes = 0

    if curr_close > curr_sma20:
        bullish_ma_votes += 1
    else:
        bearish_ma_votes += 1

    if curr_ema9 > curr_ema21:
        bullish_ma_votes += 1
    else:
        bearish_ma_votes += 1

    if curr_sma50 is not None:
        if curr_close > curr_sma50 and curr_sma20 > curr_sma50:
            bullish_ma_votes += 1
        elif curr_close < curr_sma50 and curr_sma20 < curr_sma50:
            bearish_ma_votes += 1

    if bullish_ma_votes >= 2 and bearish_ma_votes == 0:
        ma_alignment = "BULLISH_STACK"
        reasons.append("Moving averages positively stacked (Close > SMA20 and EMA9 > EMA21).")
    elif bearish_ma_votes >= 2 and bullish_ma_votes == 0:
        ma_alignment = "BEARISH_STACK"
        reasons.append("Moving averages negatively stacked (Close < SMA20 and EMA9 < EMA21).")
    else:
        ma_alignment = "MIXED"
        reasons.append("Moving average alignments are conflicting or flat.")

    # 2. ADX & Directional Strength
    adx_val = None
    dir_bias = "NEUTRAL"
    trend_str = "MODERATE"

    if len(df) >= 28:
        adx_s, p_di, m_di = calculate_adx(h, l, c, period=14)
        if not np.isnan(adx_s.iloc[-1]):
            adx_val = round(float(adx_s.iloc[-1]), 2)
            curr_pdi = float(p_di.iloc[-1])
            curr_mdi = float(m_di.iloc[-1])

            if adx_val >= 25.0:
                trend_str = "STRONG"
            elif adx_val < 20.0:
                trend_str = "WEAK"
            else:
                trend_str = "MODERATE"

            if curr_pdi > curr_mdi:
                dir_bias = "BULLISH"
                reasons.append(f"ADX at {adx_val:.1f} with +DI ({curr_pdi:.1f}) > -DI ({curr_mdi:.1f}).")
            else:
                dir_bias = "BEARISH"
                reasons.append(f"ADX at {adx_val:.1f} with -DI ({curr_mdi:.1f}) > +DI ({curr_pdi:.1f}).")

    # 3. Market Structure Bias
    ms_state = analyze_market_structure(df)
    ms_bias = ms_state.structure_bias
    if ms_bias == "BULLISH":
        reasons.append("Causal market structure confirms Higher Highs (HH) and Higher Lows (HL).")
    elif ms_bias == "BEARISH":
        reasons.append("Causal market structure confirms Lower Highs (LH) and Lower Lows (LL).")

    # 4. Synthesize Overall Trend
    bullish_signals = (ma_alignment == "BULLISH_STACK") + (dir_bias == "BULLISH") + (ms_bias == "BULLISH")
    bearish_signals = (ma_alignment == "BEARISH_STACK") + (dir_bias == "BEARISH") + (ms_bias == "BEARISH")

    if bullish_signals >= 2 and bearish_signals == 0:
        trend_state = "BULLISH"
    elif bearish_signals >= 2 and bullish_signals == 0:
        trend_state = "BEARISH"
    elif trend_str == "WEAK" and ms_bias == "SIDEWAYS":
        trend_state = "SIDEWAYS"
    else:
        trend_state = "MIXED"

    return TrendAnalysisResult(
        trend_state=trend_state,
        trend_strength=trend_str,
        adx_value=adx_val,
        directional_bias=dir_bias,
        ma_alignment=ma_alignment,
        market_structure_bias=ms_bias,
        primary_reasons=reasons,
        factor_scores={
            "bullish_votes": bullish_signals,
            "bearish_votes": bearish_signals,
            "adx": adx_val,
        },
    )
