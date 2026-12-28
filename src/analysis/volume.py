"""
Deterministic Volume and Buyer/Seller Analysis Engine.
Analyzes relative volume, volume spikes, price-volume confirmation, and divergence.
Maintains transparent, empirical disclosures regarding OHLCV limitations.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.analysis.indicators import calculate_relative_volume, calculate_sma


class VolumeAnalysisResult(BaseModel):
    current_volume: float
    average_volume_20: float
    relative_volume: float
    is_volume_spike: bool = False
    volume_trend: str = "NORMAL"  # "EXPANDING", "CONTRACTING", "NORMAL"
    price_volume_confirmation: str  # "CONFIRMED_BULLISH", "CONFIRMED_BEARISH", "DIVERGENCE_BULLISH", "DIVERGENCE_BEARISH", "NEUTRAL"
    breakout_volume_confirmed: bool = False
    summary: str
    limitations_disclosed: str = (
        "Note: Ordinary OHLCV volume records total executed transactions; "
        "it cannot measure net aggressive buyer vs seller order flow without tick/order-book depth."
    )


def analyze_volume(df: pd.DataFrame, period: int = 20) -> VolumeAnalysisResult:
    """
    Performs volume confirmation and anomaly analysis on the latest completed candles.
    """
    if df.empty or len(df) < period:
        return VolumeAnalysisResult(
            current_volume=0.0,
            average_volume_20=0.0,
            relative_volume=1.0,
            price_volume_confirmation="NEUTRAL",
            summary="INSUFFICIENT_DATA: Requires at least 20 historical candles for volume analysis.",
        )

    vol = df["volume"]
    close = df["close"]

    vol_sma = calculate_sma(vol, period)
    rvol_series = calculate_relative_volume(vol, period)

    curr_vol = float(vol.iloc[-1])
    avg_vol = float(vol_sma.iloc[-1]) if not np.isnan(vol_sma.iloc[-1]) else curr_vol
    curr_rvol = float(rvol_series.iloc[-1]) if not np.isnan(rvol_series.iloc[-1]) else 1.0

    is_spike = curr_rvol >= 2.0

    # Volume expansion / contraction over recent 3 bars
    recent_vol = vol.tail(3).values
    if len(recent_vol) == 3:
        if recent_vol[2] > recent_vol[1] > recent_vol[0]:
            vol_trend = "EXPANDING"
        elif recent_vol[2] < recent_vol[1] < recent_vol[0]:
            vol_trend = "CONTRACTING"
        else:
            vol_trend = "NORMAL"
    else:
        vol_trend = "NORMAL"

    # Price vs Volume confirmation over latest 2 bars
    price_change = close.iloc[-1] - close.iloc[-2]
    vol_change = vol.iloc[-1] - vol.iloc[-2]

    if price_change > 0:
        if vol_change > 0 and curr_rvol >= 1.2:
            pv_conf = "CONFIRMED_BULLISH"
            summary = f"Bullish price advance confirmed by expanding volume (RVOL: {curr_rvol:.2f}x)."
        elif vol_change < 0 or curr_rvol < 0.8:
            pv_conf = "DIVERGENCE_BEARISH"
            summary = f"Volume divergence warning: Price rising on declining volume (RVOL: {curr_rvol:.2f}x)."
        else:
            pv_conf = "NEUTRAL"
            summary = f"Moderate volume during upward advance (RVOL: {curr_rvol:.2f}x)."
    elif price_change < 0:
        if vol_change > 0 and curr_rvol >= 1.2:
            pv_conf = "CONFIRMED_BEARISH"
            summary = f"Bearish price decline confirmed by expanding volume (RVOL: {curr_rvol:.2f}x)."
        elif vol_change < 0 or curr_rvol < 0.8:
            pv_conf = "DIVERGENCE_BULLISH"
            summary = f"Volume absorption warning: Price declining on contracting volume (RVOL: {curr_rvol:.2f}x)."
        else:
            pv_conf = "NEUTRAL"
            summary = f"Moderate volume during downward move (RVOL: {curr_rvol:.2f}x)."
    else:
        pv_conf = "NEUTRAL"
        summary = f"Price unchanged. Volume: {curr_vol:,.0f} (RVOL: {curr_rvol:.2f}x)."

    breakout_confirmed = is_spike and (pv_conf in ("CONFIRMED_BULLISH", "CONFIRMED_BEARISH"))

    return VolumeAnalysisResult(
        current_volume=curr_vol,
        average_volume_20=avg_vol,
        relative_volume=round(curr_rvol, 2),
        is_volume_spike=is_spike,
        volume_trend=vol_trend,
        price_volume_confirmation=pv_conf,
        breakout_volume_confirmed=breakout_confirmed,
        summary=summary,
    )
