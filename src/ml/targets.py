"""Target labeling engine for machine learning with forward horizons and no look-ahead leakage."""

from enum import Enum
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict


class PriceDirection(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    SIDEWAYS = "SIDEWAYS"


class TargetConfig(BaseModel):
    """Parameters defining target calculation."""
    model_config = ConfigDict(frozen=True)

    horizon_bars: int = Field(3, ge=1, le=20, description="Forward bars horizon (e.g. 1, 3, 5)")
    up_threshold_pct: float = Field(1.0, gt=0.0, description="Minimum positive return % required for UP class")
    down_threshold_pct: float = Field(1.0, gt=0.0, description="Minimum negative return % required for DOWN class")
    use_volatility_threshold: bool = Field(False, description="Whether to scale threshold by recent ATR/volatility")
    atr_volatility_multiplier: float = Field(0.5, gt=0.0, description="ATR multiplier when volatility scaling is enabled")


def create_forward_labels(
    df: pd.DataFrame,
    config: TargetConfig,
    price_col: str = "close",
) -> Tuple[pd.Series, pd.Series]:
    """Calculate forward percentage returns and discrete 3-class target labels.
    
    Parameters
    ----------
    df : pd.DataFrame
        Chronologically sorted candle DataFrame.
    config : TargetConfig
        Forward horizon and threshold boundaries.
    price_col : str
        Price column used to compute forward return (default 'close').
        
    Returns
    -------
    Tuple[pd.Series, pd.Series]
        (target_series, forward_return_series)
        Rows where future outcome is unknown (the last horizon_bars rows) are np.nan.
    """
    if price_col not in df.columns:
        raise KeyError(f"Price column '{price_col}' not found in DataFrame.")

    prices = df[price_col].astype(float)
    h = config.horizon_bars

    # Future price at t + h
    future_price = prices.shift(-h)

    # Forward return % = (FuturePrice - CurrentPrice) / CurrentPrice * 100
    forward_return = (future_price - prices) / prices * 100.0

    # Dynamic or fixed threshold calculation
    if config.use_volatility_threshold and "high" in df.columns and "low" in df.columns:
        from src.analysis.indicators import calculate_atr
        atr_series = calculate_atr(df["high"], df["low"], df["close"], 14)
        dynamic_pct = (atr_series / prices) * 100.0 * config.atr_volatility_multiplier
        # Ensure threshold is bounded reasonably
        up_th = dynamic_pct.clip(lower=0.2, upper=5.0)
        down_th = dynamic_pct.clip(lower=0.2, upper=5.0)
    else:
        up_th = config.up_threshold_pct
        down_th = config.down_threshold_pct

    # Categorization:
    # UP: return >= up_threshold_pct
    # DOWN: return <= -down_threshold_pct
    # SIDEWAYS: return between (-down_threshold_pct, up_threshold_pct)
    labels = pd.Series(index=df.index, dtype=object)

    up_mask = forward_return >= up_th
    down_mask = forward_return <= -down_th
    sideways_mask = (~up_mask) & (~down_mask) & forward_return.notna()

    labels[up_mask] = PriceDirection.UP.value
    labels[down_mask] = PriceDirection.DOWN.value
    labels[sideways_mask] = PriceDirection.SIDEWAYS.value

    # Explicit NaN for final horizon_bars rows
    labels.iloc[-h:] = np.nan
    forward_return.iloc[-h:] = np.nan

    return labels, forward_return
