"""
Phase 12E Experimental Strategy Suite.
Implements:
- Experiment A: Multi-Timeframe Relative Strength (20D, 50D, Benchmark, Sector)
- Experiment B: Momentum Confirmation (Price Momentum, MA 20/50 Alignment, Volume Surge, ATR Volatility Gate)
- Experiment C: Donchian 20-Day Resistance Breakout with Volume Expansion & ATR Normalization
- Experiment D: Macro Regime Filtered Opportunity Engine (Only Strong Bullish / Bullish Regimes)
- Experiment E: Low-Turnover Swing Strategy (10-Day & 20-Day Holding Horizons)
- Experiment F: Simple Baselines (Buy & Hold, Random Selection, Simple 20D Momentum, Zero-Return, Ridge, Phase 12D Baseline)
- Frequency Variants (A: Default, B: Strict Confidence, C: Min R/R 2.0, D: RS Filter, E: Regime Filter, G: Combined)
"""

import os
import sys
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType
from src.analysis.indicators import calculate_sma, calculate_ema, calculate_atr, calculate_rsi


class ExperimentalStrategyBase:
    """Base class for all Phase 12E experimental strategies."""

    def __init__(self, name: str, version: str = "1.0", horizon_bars: int = 5):
        self.name = name
        self.version = version
        self.horizon_bars = horizon_bars

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Returns: (should_enter, confidence_score_0_to_100, metadata)
        """
        raise NotImplementedError


class StrategyA_RelativeStrength(ExperimentalStrategyBase):
    """Experiment A: Relative Strength Strategy (20D, 50D vs Benchmark)."""

    def __init__(self, horizon_bars: int = 5, min_rs_20: float = 2.0, min_rs_50: float = 3.0):
        super().__init__("ExpA_RelativeStrength", "1.0", horizon_bars)
        self.min_rs_20 = min_rs_20
        self.min_rs_50 = min_rs_50

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        if len(stock_df) < 55 or benchmark_df is None or len(benchmark_df) < 55:
            return False, 0.0, {}

        s_close = stock_df["close"]
        b_close = benchmark_df["close"]

        # Stock returns
        s_ret_20 = ((s_close.iloc[-1] - s_close.iloc[-21]) / s_close.iloc[-21]) * 100.0
        s_ret_50 = ((s_close.iloc[-1] - s_close.iloc[-51]) / s_close.iloc[-51]) * 100.0

        # Benchmark returns
        b_ret_20 = ((b_close.iloc[-1] - b_close.iloc[-21]) / b_close.iloc[-21]) * 100.0
        b_ret_50 = ((b_close.iloc[-1] - b_close.iloc[-51]) / b_close.iloc[-51]) * 100.0

        # Excess relative strength
        rs_20 = s_ret_20 - b_ret_20
        rs_50 = s_ret_50 - b_ret_50

        # Both short and medium term RS must be positive and exceed threshold
        should_enter = (rs_20 >= self.min_rs_20) and (rs_50 >= self.min_rs_50)
        score = float(np.clip(50.0 + (rs_20 * 2.0) + (rs_50 * 1.5), 0.0, 100.0))

        return should_enter, score, {"rs_20": rs_20, "rs_50": rs_50}


class StrategyB_MomentumConfirmation(ExperimentalStrategyBase):
    """Experiment B: Momentum Confirmation (SMA Alignment + RSI + Volume Surge + ATR Gate)."""

    def __init__(self, horizon_bars: int = 5):
        super().__init__("ExpB_MomentumConfirmation", "1.0", horizon_bars)

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        if len(stock_df) < 55:
            return False, 0.0, {}

        close = stock_df["close"]
        vol = stock_df["volume"]

        sma20 = float(calculate_sma(close, 20).iloc[-1])
        sma50 = float(calculate_sma(close, 50).iloc[-1])
        c = float(close.iloc[-1])

        # RSI
        rsi_series = calculate_rsi(close, 14)
        rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0

        # Volume confirmation
        vol_sma20 = float(calculate_sma(vol, 20).iloc[-1])
        vol_ratio = float(vol.iloc[-1] / vol_sma20) if vol_sma20 > 0 else 1.0

        # ATR Volatility Gate
        atr_series = calculate_atr(stock_df["high"], stock_df["low"], stock_df["close"], 14)
        atr = float(atr_series.iloc[-1]) if not atr_series.empty else c * 0.02
        atr_pct = (atr / c) * 100.0

        # Conditions: Trend alignment (Price > SMA20 > SMA50), RSI healthy momentum (52-70),
        # Volume expansion (>1.2x 20d avg), reasonable volatility (0.8% - 3.5%)
        trend_ok = (c > sma20) and (sma20 > sma50)
        rsi_ok = (52.0 <= rsi <= 72.0)
        vol_ok = (vol_ratio >= 1.15)
        volat_ok = (0.8 <= atr_pct <= 3.8)

        should_enter = trend_ok and rsi_ok and vol_ok and volat_ok
        score = 50.0
        if trend_ok: score += 15.0
        if rsi_ok: score += 15.0
        if vol_ok: score += 10.0
        if volat_ok: score += 10.0

        return should_enter, score, {"rsi": rsi, "vol_ratio": vol_ratio, "atr_pct": atr_pct}


class StrategyC_BreakoutResearch(ExperimentalStrategyBase):
    """Experiment C: Donchian 20-Day Resistance Breakout with ATR Range Expansion."""

    def __init__(self, horizon_bars: int = 5):
        super().__init__("ExpC_BreakoutResearch", "1.0", horizon_bars)

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        if len(stock_df) < 30:
            return False, 0.0, {}

        high = stock_df["high"]
        close = stock_df["close"]
        vol = stock_df["volume"]

        # 20-day high excluding current bar
        donchian_high_20 = float(high.iloc[-21:-1].max()) if len(high) >= 21 else float(high.max())
        last_close = float(close.iloc[-1])
        last_high = float(high.iloc[-1])

        # Breakout occurs if today's high or close broke above 20-day high
        broke_out = (last_close > donchian_high_20)

        # Volume expansion
        vol_sma20 = float(calculate_sma(vol, 20).iloc[-1])
        vol_surge = (float(vol.iloc[-1]) >= 1.3 * vol_sma20) if vol_sma20 > 0 else False

        should_enter = broke_out and vol_surge
        score = 50.0
        if broke_out: score += 25.0
        if vol_surge: score += 25.0

        return should_enter, score, {"donchian_high": donchian_high_20, "vol_surge": vol_surge}


class StrategyD_RegimeFiltered(ExperimentalStrategyBase):
    """Experiment D: Macro Regime Filtered Opportunity (Only executes in BULLISH/STRONG_BULLISH regimes)."""

    def __init__(self, base_strategy: ExperimentalStrategyBase):
        super().__init__(f"ExpD_RegimeGated_{base_strategy.name}", "1.0", base_strategy.horizon_bars)
        self.base_strategy = base_strategy

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        # Hard gate: Only trade when macro market regime is BULLISH or STRONG_BULLISH
        if regime_str not in ("BULLISH", "STRONG_BULLISH"):
            return False, 0.0, {"reason": "REGIME_BLOCKED", "regime": regime_str}

        return self.base_strategy.generate_signal(stock_df, benchmark_df, regime_str)


class StrategyE_LowTurnoverSwing(ExperimentalStrategyBase):
    """Experiment E: Low-Turnover Swing Strategy (10-Day or 20-Day Horizon to reduce fee drag)."""

    def __init__(self, horizon_bars: int = 15):
        super().__init__(f"ExpE_LowTurnoverSwing_{horizon_bars}D", "1.0", horizon_bars)

    def generate_signal(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        regime_str: str = "SIDEWAYS",
    ) -> Tuple[bool, float, Dict[str, Any]]:
        if len(stock_df) < 60:
            return False, 0.0, {}

        close = stock_df["close"]
        c = float(close.iloc[-1])
        sma50 = float(calculate_sma(close, 50).iloc[-1])
        sma200 = float(calculate_sma(close, 200).iloc[-1]) if len(close) >= 200 else sma50

        # Low-turnover swing setup: Established long-term uptrend (Close > SMA50 > SMA200)
        # Pullback into SMA50 support: Close within 2% of SMA50
        in_uptrend = (c > sma50) and (sma50 > sma200)
        near_support = (0.98 * sma50 <= c <= 1.03 * sma50)

        should_enter = in_uptrend and near_support
        score = 75.0 if should_enter else 40.0

        return should_enter, score, {"uptrend": in_uptrend, "near_support": near_support}


# Simple Baselines (Experiment F)
class Baseline_SimpleMomentum(ExperimentalStrategyBase):
    def __init__(self, horizon_bars: int = 5):
        super().__init__("Baseline_Simple20DMomentum", "1.0", horizon_bars)

    def generate_signal(self, stock_df, benchmark_df=None, regime_str="SIDEWAYS"):
        if len(stock_df) < 25: return False, 0.0, {}
        c = stock_df["close"]
        ret_20 = (c.iloc[-1] - c.iloc[-21]) / c.iloc[-21]
        should = ret_20 > 0.02
        return should, 60.0 if should else 40.0, {"ret_20": ret_20}


class Baseline_Random(ExperimentalStrategyBase):
    def __init__(self, horizon_bars: int = 5, seed: int = 42):
        super().__init__("Baseline_RandomSelection", "1.0", horizon_bars)
        self.rng = np.random.RandomState(seed)

    def generate_signal(self, stock_df, benchmark_df=None, regime_str="SIDEWAYS"):
        should = self.rng.rand() > 0.60
        return should, 50.0, {}
