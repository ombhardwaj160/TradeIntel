"""
Macro Market Regime Classifier for Indian Equities.
Evaluates NIFTY 50, BANK NIFTY, and INDIA VIX trends, moving average alignment,
and volatility dispersion to classify broader market conditions.
"""

from enum import Enum
from typing import Dict, Any, Optional, List
from datetime import datetime, date
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from src.analysis.indicators import calculate_sma, calculate_atr


class MarketRegime(str, Enum):
    STRONG_BULLISH = "STRONG_BULLISH"
    BULLISH = "BULLISH"
    SIDEWAYS = "SIDEWAYS"
    BEARISH = "BEARISH"
    STRONG_BEARISH = "STRONG_BEARISH"
    HIGH_VOLATILITY_UNCERTAIN = "HIGH_VOLATILITY_UNCERTAIN"


class MarketRegimeResult:
    def __init__(
        self,
        regime: MarketRegime,
        confidence: float,
        nifty_price: float,
        nifty_20d_ret: float,
        vix_level: float,
        rationale: str,
        metrics: Dict[str, Any],
        as_of_date: str,
        is_stale: bool = False,
    ):
        self.regime = regime
        self.confidence = round(confidence, 2)
        self.nifty_price = round(nifty_price, 2)
        self.nifty_20d_ret = round(nifty_20d_ret, 2)
        self.vix_level = round(vix_level, 2)
        self.rationale = rationale
        self.metrics = metrics
        self.as_of_date = as_of_date
        self.is_stale = is_stale

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime.value,
            "confidence": self.confidence,
            "nifty_price": self.nifty_price,
            "nifty_20d_ret": self.nifty_20d_ret,
            "vix_level": self.vix_level,
            "rationale": self.rationale,
            "metrics": self.metrics,
            "as_of_date": self.as_of_date,
            "is_stale": self.is_stale,
        }


class MarketRegimeClassifier:
    """Classifies current macro Indian market structure using genuine historical benchmarks."""

    def __init__(self, candle_store: ParquetCandleStore):
        self.candle_store = candle_store

    def classify_regime(self, as_of_date: Optional[date] = None) -> MarketRegimeResult:
        """Evaluates NIFTY 50, BANK NIFTY, and INDIA VIX to determine current regime."""
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        bank_df = self.candle_store.load_candles("NSE:BANKNIFTY", "1d", "NSE")
        vix_df = self.candle_store.load_candles("NSE:INDIAVIX", "1d", "NSE")

        if nifty_df is None or len(nifty_df) < 60:
            return MarketRegimeResult(
                regime=MarketRegime.HIGH_VOLATILITY_UNCERTAIN,
                confidence=0.2,
                nifty_price=0.0,
                nifty_20d_ret=0.0,
                vix_level=20.0,
                rationale="Insufficient NIFTY 50 benchmark historical data available.",
                metrics={},
                as_of_date=str(date.today()),
                is_stale=True,
            )

        # Filter by as_of_date if historical simulation
        if as_of_date is not None:
            nifty_df = nifty_df[pd.to_datetime(nifty_df["timestamp"]).dt.date <= as_of_date]
            if bank_df is not None:
                bank_df = bank_df[pd.to_datetime(bank_df["timestamp"]).dt.date <= as_of_date]
            if vix_df is not None:
                vix_df = vix_df[pd.to_datetime(vix_df["timestamp"]).dt.date <= as_of_date]

        if len(nifty_df) < 50:
            return MarketRegimeResult(
                regime=MarketRegime.HIGH_VOLATILITY_UNCERTAIN,
                confidence=0.2,
                nifty_price=0.0,
                nifty_20d_ret=0.0,
                vix_level=20.0,
                rationale="Historical slice shorter than minimum 50 bars.",
                metrics={},
                as_of_date=str(date.today()),
                is_stale=True,
            )

        last_candle = nifty_df.iloc[-1]
        nifty_close = float(last_candle["close"])
        date_str = str(last_candle["timestamp"])[:10]

        # 1. NIFTY Moving Averages
        sma20 = float(calculate_sma(nifty_df["close"], period=20).iloc[-1])
        sma50 = float(calculate_sma(nifty_df["close"], period=50).iloc[-1])
        sma200 = float(calculate_sma(nifty_df["close"], period=200).iloc[-1]) if len(nifty_df) >= 200 else sma50

        # 2. 20-Day Momentum
        prev_close_20d = float(nifty_df["close"].iloc[-21]) if len(nifty_df) > 20 else nifty_close
        nifty_20d_ret = ((nifty_close - prev_close_20d) / prev_close_20d) * 100.0

        # 3. INDIA VIX Volatility
        vix_val = 15.0
        if vix_df is not None and not vix_df.empty:
            vix_val = float(vix_df["close"].iloc[-1])

        # 4. BANK NIFTY confirmation
        bank_bullish = False
        if bank_df is not None and len(bank_df) >= 50:
            bank_close = float(bank_df["close"].iloc[-1])
            bank_sma50 = float(calculate_sma(bank_df["close"], period=50).iloc[-1])
            bank_bullish = bank_close > bank_sma50

        # 5. Volatility / ATR percentage
        atr14_series = calculate_atr(nifty_df["high"], nifty_df["low"], nifty_df["close"], period=14)
        atr14 = float(atr14_series.iloc[-1]) if not atr14_series.empty else (nifty_close * 0.01)
        atr_pct = (atr14 / nifty_close) * 100.0

        metrics = {
            "nifty_close": nifty_close,
            "sma20": sma20,
            "sma50": sma50,
            "sma200": sma200,
            "nifty_20d_ret_pct": nifty_20d_ret,
            "india_vix": vix_val,
            "banknifty_bullish": bank_bullish,
            "nifty_atr_pct": atr_pct,
        }

        # 6. Regime Classification Rules
        if vix_val >= 22.0 or atr_pct >= 2.2:
            regime = MarketRegime.HIGH_VOLATILITY_UNCERTAIN
            confidence = 0.50
            rationale = f"Elevated market volatility (VIX: {vix_val:.1f}, ATR: {atr_pct:.2f}%). High uncertainty; directional edge reduced."
        elif nifty_close > sma20 and sma20 > sma50 and sma50 > sma200 and nifty_20d_ret >= 2.0 and bank_bullish:
            regime = MarketRegime.STRONG_BULLISH
            confidence = 0.85
            rationale = f"Full moving average alignment (Price > SMA20 > SMA50 > SMA200) with strong 20D momentum (+{nifty_20d_ret:.1f}%) and banking sector confirmation."
        elif nifty_close > sma50 and nifty_close > sma200 and nifty_20d_ret > 0:
            regime = MarketRegime.BULLISH
            confidence = 0.70
            rationale = f"NIFTY holding above 50-day and 200-day SMAs with positive momentum (+{nifty_20d_ret:.1f}%)."
        elif nifty_close < sma20 and sma20 < sma50 and sma50 < sma200 and nifty_20d_ret <= -2.5:
            regime = MarketRegime.STRONG_BEARISH
            confidence = 0.80
            rationale = f"Full downward moving average cascading (Price < SMA20 < SMA50 < SMA200) with severe 20D drawdown ({nifty_20d_ret:.1f}%)."
        elif nifty_close < sma50 and nifty_close < sma200:
            regime = MarketRegime.BEARISH
            confidence = 0.65
            rationale = f"NIFTY trading below both intermediate (SMA50) and long-term (SMA200) trend lines."
        else:
            regime = MarketRegime.SIDEWAYS
            confidence = 0.60
            rationale = f"Range-bound consolidation around key moving averages (20D return: {nifty_20d_ret:+.1f}%, VIX: {vix_val:.1f})."

        return MarketRegimeResult(
            regime=regime,
            confidence=confidence,
            nifty_price=nifty_close,
            nifty_20d_ret=nifty_20d_ret,
            vix_level=vix_val,
            rationale=rationale,
            metrics=metrics,
            as_of_date=date_str,
            is_stale=False,
        )
