"""
Structured Quantitative Analysis Report Generator and Serializer.
Compiles indicators, patterns, market structure, support/resistance, volume, and signals into JSON.
"""

import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.analysis.indicators import calculate_all_indicators
from src.analysis.candles import detect_candle_patterns, CandlePatternMatch
from src.analysis.trend import analyze_trend, TrendAnalysisResult
from src.analysis.market_structure import analyze_market_structure, MarketStructureState
from src.analysis.support_resistance import calculate_support_resistance_zones, PriceZone
from src.analysis.volume import analyze_volume, VolumeAnalysisResult
from src.analysis.signals import evaluate_technical_setup, TechnicalSignalResult
from src.data.quality import validate_market_data


class AnalysisReport(BaseModel):
    instrument_id: str
    exchange: str
    timeframe: str
    latest_candle_timestamp: datetime
    is_synthetic: bool = False
    data_quality_clean: bool = True
    key_indicators: Dict[str, Optional[float]] = Field(default_factory=dict)
    trend: TrendAnalysisResult
    patterns: List[CandlePatternMatch] = Field(default_factory=list)
    market_structure: MarketStructureState
    support_resistance_zones: List[PriceZone] = Field(default_factory=list)
    volume_analysis: VolumeAnalysisResult
    setup_evaluation: TechnicalSignalResult
    supporting_evidence: List[str] = Field(default_factory=list)
    contradicting_evidence: List[str] = Field(default_factory=list)
    known_limitations: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def generate_analysis_report(
    df: pd.DataFrame,
    instrument_id: str = "NSE:UNKNOWN",
    exchange: str = "NSE",
    timeframe: str = "1d",
    is_synthetic: bool = False,
) -> AnalysisReport:
    """
    Generates an end-to-end deterministic technical analysis report from historical candles.
    """
    if df.empty:
        raise ValueError("Cannot generate analysis report for an empty dataset.")

    # Quality check
    q_report = validate_market_data(df, timeframe=timeframe, strict=False)

    # Immutably calculate indicators
    df_ind = calculate_all_indicators(df)
    latest_row = df_ind.iloc[-1]
    latest_ts = pd.to_datetime(latest_row["timestamp"]).to_pydatetime() if "timestamp" in latest_row else datetime.now(timezone.utc)

    # Component evaluations
    trend_res = analyze_trend(df_ind)
    patterns = detect_candle_patterns(df_ind.tail(20))
    ms_state = analyze_market_structure(df_ind)
    sr_zones = calculate_support_resistance_zones(df_ind)
    vol_res = analyze_volume(df_ind)
    setup_res = evaluate_technical_setup(df_ind, instrument_id=instrument_id, timeframe=timeframe)

    # Key indicators map (replacing NaNs with None for clean JSON serialization)
    def clean_num(val):
        if val is None or np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 2)

    key_ind = {
        "close": clean_num(latest_row["close"]),
        "sma_20": clean_num(latest_row.get("sma_20")),
        "sma_50": clean_num(latest_row.get("sma_50")),
        "ema_9": clean_num(latest_row.get("ema_9")),
        "ema_21": clean_num(latest_row.get("ema_21")),
        "rsi_14": clean_num(latest_row.get("rsi_14")),
        "atr_14": clean_num(latest_row.get("atr_14")),
        "adx": clean_num(latest_row.get("adx")),
        "rvol": clean_num(latest_row.get("rvol")),
        "vwap": clean_num(latest_row.get("vwap")),
    }

    limitations = [
        "Analysis is strictly rule-based and descriptive; no ML prediction has been applied.",
        "Technical analysis indicates historical patterns, not guaranteed future market behavior.",
    ]
    if is_synthetic:
        limitations.append("SYNTHETIC DATA: This report evaluates a synthetic test fixture, NOT real exchange data.")

    return AnalysisReport(
        instrument_id=instrument_id,
        exchange=exchange,
        timeframe=timeframe,
        latest_candle_timestamp=latest_ts,
        is_synthetic=is_synthetic,
        data_quality_clean=q_report.is_valid,
        key_indicators=key_ind,
        trend=trend_res,
        patterns=patterns,
        market_structure=ms_state,
        support_resistance_zones=sr_zones,
        volume_analysis=vol_res,
        setup_evaluation=setup_res,
        supporting_evidence=setup_res.supporting_observations,
        contradicting_evidence=setup_res.contradicting_observations,
        known_limitations=limitations,
    )
