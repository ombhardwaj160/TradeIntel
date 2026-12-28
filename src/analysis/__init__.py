"""
Technical Analysis Engine Package.
Deterministic indicators, candlestick patterns, market structure, support/resistance, volume, and signals.
"""

from src.analysis.indicators import (
    calculate_sma,
    calculate_ema,
    calculate_rsi,
    calculate_atr,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_adx,
    calculate_relative_volume,
    calculate_vwap,
    calculate_all_indicators,
)
from src.analysis.candles import (
    calculate_candle_geometry,
    detect_candle_patterns,
    CandlePatternMatch,
)
from src.analysis.market_structure import (
    find_swing_points,
    analyze_market_structure,
    SwingPoint,
    MarketStructureState,
)
from src.analysis.support_resistance import (
    calculate_support_resistance_zones,
    cluster_price_levels,
    PriceZone,
)
from src.analysis.volume import (
    analyze_volume,
    VolumeAnalysisResult,
)
from src.analysis.trend import (
    analyze_trend,
    TrendAnalysisResult,
)
from src.analysis.signals import (
    evaluate_technical_setup,
    TechnicalSignalResult,
)
from src.analysis.report import (
    generate_analysis_report,
    AnalysisReport,
)

__all__ = [
    "calculate_sma",
    "calculate_ema",
    "calculate_rsi",
    "calculate_atr",
    "calculate_macd",
    "calculate_bollinger_bands",
    "calculate_adx",
    "calculate_relative_volume",
    "calculate_vwap",
    "calculate_all_indicators",
    "calculate_candle_geometry",
    "detect_candle_patterns",
    "CandlePatternMatch",
    "find_swing_points",
    "analyze_market_structure",
    "SwingPoint",
    "MarketStructureState",
    "calculate_support_resistance_zones",
    "cluster_price_levels",
    "PriceZone",
    "analyze_volume",
    "VolumeAnalysisResult",
    "analyze_trend",
    "TrendAnalysisResult",
    "evaluate_technical_setup",
    "TechnicalSignalResult",
    "generate_analysis_report",
    "AnalysisReport",
]
