"""Trading strategies for backtesting engine."""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import pandas as pd
from pydantic import BaseModel, ConfigDict
from src.risk.models import TradeDirection
from src.analysis.indicators import calculate_sma, calculate_atr
from src.analysis.signals import evaluate_technical_setup, TechnicalSignalResult


class StrategySignal(BaseModel):
    """Trading signal generated on completed candle at index i."""
    model_config = ConfigDict(frozen=True)

    direction: TradeDirection
    stop_loss: float
    target: Optional[float] = None
    reason: str


class BaseStrategy(ABC):
    """Abstract trading strategy interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the strategy."""
        pass

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> Optional[StrategySignal]:
        """Evaluate completed candle at current_idx using past data only df.iloc[:current_idx+1].
        
        Must return StrategySignal if entry condition met, or None.
        """
        pass


class BuyAndHoldStrategy(BaseStrategy):
    """Benchmark strategy: Enter LONG on the very first bar and hold."""

    @property
    def name(self) -> str:
        return "Buy and Hold Benchmark"

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> Optional[StrategySignal]:
        if current_idx == 0:
            c = float(df["close"].iloc[0])
            # Far stop loss so it behaves as an investment benchmark
            return StrategySignal(
                direction=TradeDirection.LONG,
                stop_loss=round(c * 0.01, 2),
                target=None,
                reason="Initial benchmark allocation",
            )
        return None


class MovingAverageCrossStrategy(BaseStrategy):
    """Trend strategy: Fast SMA crosses above Slow SMA with ATR-based stop-loss and 2R target."""

    def __init__(self, fast_period: int = 10, slow_period: int = 30, atr_multiplier: float = 2.0, rr_multiple: float = 2.0):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.atr_multiplier = atr_multiplier
        self.rr_multiple = rr_multiple

    @property
    def name(self) -> str:
        return f"SMA Trend Cross ({self.fast_period}/{self.slow_period})"

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> Optional[StrategySignal]:
        if current_idx < self.slow_period:
            return None

        # Work on causal window
        sub_df = df.iloc[: current_idx + 1]
        fast_sma = calculate_sma(sub_df["close"], self.fast_period)
        slow_sma = calculate_sma(sub_df["close"], self.slow_period)
        atr_series = calculate_atr(sub_df["high"], sub_df["low"], sub_df["close"], 14)

        if pd.isna(fast_sma.iloc[-1]) or pd.isna(slow_sma.iloc[-1]) or pd.isna(atr_series.iloc[-1]):
            return None

        prev_fast = fast_sma.iloc[-2]
        prev_slow = slow_sma.iloc[-2]
        curr_fast = fast_sma.iloc[-1]
        curr_slow = slow_sma.iloc[-1]
        curr_close = float(sub_df["close"].iloc[-1])
        curr_atr = float(atr_series.iloc[-1])

        # Bullish Crossover: Fast crosses above Slow
        if prev_fast <= prev_slow and curr_fast > curr_slow:
            stop = round(curr_close - (curr_atr * self.atr_multiplier), 2)
            if stop <= 0:
                stop = round(curr_close * 0.95, 2)
            risk = curr_close - stop
            target = round(curr_close + (risk * self.rr_multiple), 2)

            return StrategySignal(
                direction=TradeDirection.LONG,
                stop_loss=stop,
                target=target,
                reason=f"Bullish SMA cross ({self.fast_period} > {self.slow_period})",
            )

        return None


class TechnicalSetupStrategy(BaseStrategy):
    """Strategy utilizing Phase 3 technical analysis setup classifier (BOS, candles, volume, trend)."""

    def __init__(self, atr_multiplier: float = 1.5, rr_multiple: float = 2.0):
        self.atr_multiplier = atr_multiplier
        self.rr_multiple = rr_multiple

    @property
    def name(self) -> str:
        return "Phase 3 Technical Setup Engine"

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> Optional[StrategySignal]:
        if current_idx < 30:
            return None

        sub_df = df.iloc[: current_idx + 1]
        setup_eval = evaluate_technical_setup(sub_df)
        curr_close = float(sub_df["close"].iloc[-1])

        atr_series = calculate_atr(sub_df["high"], sub_df["low"], sub_df["close"], 14)
        curr_atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else curr_close * 0.02

        if setup_eval.setup_classification in ("POTENTIAL_BULLISH_SETUP", "BREAKOUT_WATCH"):
            stop = round(curr_close - (curr_atr * self.atr_multiplier), 2)
            if stop <= 0:
                stop = round(curr_close * 0.95, 2)
            risk = curr_close - stop
            target = round(curr_close + (risk * self.rr_multiple), 2)

            return StrategySignal(
                direction=TradeDirection.LONG,
                stop_loss=stop,
                target=target,
                reason=f"{setup_eval.setup_classification}: {setup_eval.explicit_reason}",
            )

        return None
