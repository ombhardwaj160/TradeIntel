"""
Multi-Factor Feature Extraction Engine for Five-Day Opportunities.
Calculates normalized factor scores (0 to 100) across Relative Strength,
Sector Performance, Trend Quality, Momentum, Volume, Volatility, and Data Quality.
"""

from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from src.analysis.indicators import calculate_sma, calculate_rsi, calculate_atr
from src.analysis.support_resistance import calculate_support_resistance_zones
from src.analysis.market_regime import MarketRegimeResult, MarketRegime


class StockFactorScores:
    """Container for individual normalized factor scores (0.0 to 100.0)."""

    def __init__(
        self,
        symbol: str,
        relative_strength: float,
        sector_strength: float,
        momentum: float,
        trend_quality: float,
        volume_confirmation: float,
        volatility: float,
        price_structure: float,
        regime_compatibility: float,
        risk_reward: float,
        data_quality: float,
        raw_metrics: Dict[str, Any],
    ):
        self.symbol = symbol.upper()
        self.relative_strength = round(float(np.clip(relative_strength, 0.0, 100.0)), 1)
        self.sector_strength = round(float(np.clip(sector_strength, 0.0, 100.0)), 1)
        self.momentum = round(float(np.clip(momentum, 0.0, 100.0)), 1)
        self.trend_quality = round(float(np.clip(trend_quality, 0.0, 100.0)), 1)
        self.volume_confirmation = round(float(np.clip(volume_confirmation, 0.0, 100.0)), 1)
        self.volatility = round(float(np.clip(volatility, 0.0, 100.0)), 1)
        self.price_structure = round(float(np.clip(price_structure, 0.0, 100.0)), 1)
        self.regime_compatibility = round(float(np.clip(regime_compatibility, 0.0, 100.0)), 1)
        self.risk_reward = round(float(np.clip(risk_reward, 0.0, 100.0)), 1)
        self.data_quality = round(float(np.clip(data_quality, 0.0, 100.0)), 1)
        self.raw_metrics = raw_metrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "relative_strength": self.relative_strength,
            "sector_strength": self.sector_strength,
            "momentum": self.momentum,
            "trend_quality": self.trend_quality,
            "volume_confirmation": self.volume_confirmation,
            "volatility": self.volatility,
            "price_structure": self.price_structure,
            "regime_compatibility": self.regime_compatibility,
            "risk_reward": self.risk_reward,
            "data_quality": self.data_quality,
            "raw_metrics": self.raw_metrics,
        }


def compute_stock_factors(
    stock_df: pd.DataFrame,
    symbol: str,
    nifty_df: Optional[pd.DataFrame] = None,
    sector_df: Optional[pd.DataFrame] = None,
    macro_regime: Optional[MarketRegimeResult] = None,
) -> StockFactorScores:
    """Computes explainable 0-100 normalized factor scores for a stock."""
    if stock_df is None or len(stock_df) < 30:
        return StockFactorScores(
            symbol=symbol,
            relative_strength=0.0,
            sector_strength=0.0,
            momentum=0.0,
            trend_quality=0.0,
            volume_confirmation=0.0,
            volatility=0.0,
            price_structure=0.0,
            regime_compatibility=0.0,
            risk_reward=0.0,
            data_quality=10.0,
            raw_metrics={"error": "Insufficient bars (<30)"},
        )

    # Window cap to 250 bars (1 trading year) for fast causal factor computation
    if len(stock_df) > 250:
        stock_df = stock_df.iloc[-250:].copy()

    last_bar = stock_df.iloc[-1]
    close = float(last_bar["close"])
    volume = float(last_bar["volume"])

    # 1. DATA QUALITY SCORE (0-100)
    bar_count = len(stock_df)
    zero_vol_count = int((stock_df["volume"] == 0).sum())
    dq_score = min(100.0, (bar_count / 250.0) * 100.0)
    if zero_vol_count > 5:
        dq_score -= min(40.0, zero_vol_count * 5.0)
    dq_score = max(10.0, dq_score)

    # 2. RELATIVE STRENGTH (vs NIFTY 50)
    rs_score = 50.0
    rs_spread_20d = 0.0
    if nifty_df is not None and len(nifty_df) >= 25:
        stock_ret_20d = ((close - float(stock_df["close"].iloc[-21])) / float(stock_df["close"].iloc[-21])) * 100.0 if len(stock_df) > 20 else 0.0
        nifty_ret_20d = ((float(nifty_df["close"].iloc[-1]) - float(nifty_df["close"].iloc[-21])) / float(nifty_df["close"].iloc[-21])) * 100.0 if len(nifty_df) > 20 else 0.0
        rs_spread_20d = stock_ret_20d - nifty_ret_20d
        # Scale: spread of -10% to +10% maps to 0 to 100
        rs_score = 50.0 + (rs_spread_20d * 3.5)

    # 3. SECTOR STRENGTH
    sector_score = 50.0
    sector_spread_20d = 0.0
    if sector_df is not None and len(sector_df) >= 25:
        sec_ret_20d = ((float(sector_df["close"].iloc[-1]) - float(sector_df["close"].iloc[-21])) / float(sector_df["close"].iloc[-21])) * 100.0 if len(sector_df) > 20 else 0.0
        sector_spread_20d = stock_ret_20d - sec_ret_20d
        sector_score = 50.0 + (sector_spread_20d * 3.5)

    # 4. MOMENTUM
    rsi_series = calculate_rsi(stock_df["close"], period=14)
    rsi_val = float(rsi_series.iloc[-1]) if not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]) else 50.0
    # Optimal momentum for 5-day setup is 50 to 65 (strong but not blow-off overbought)
    if 50.0 <= rsi_val <= 65.0:
        mom_score = 75.0 + ((rsi_val - 50.0) / 15.0) * 25.0
    elif 65.0 < rsi_val <= 75.0:
        mom_score = 80.0  # High momentum
    elif rsi_val > 75.0:
        mom_score = 40.0  # Overextended / mean-reversion risk
    elif 40.0 <= rsi_val < 50.0:
        mom_score = 50.0
    else:
        mom_score = 25.0  # Weak / oversold

    # 5. TREND QUALITY
    sma20 = float(calculate_sma(stock_df["close"], period=20).iloc[-1])
    sma50 = float(calculate_sma(stock_df["close"], period=50).iloc[-1])
    sma200 = float(calculate_sma(stock_df["close"], period=200).iloc[-1]) if len(stock_df) >= 200 else sma50
    tq_score = 50.0
    if close > sma20 and sma20 > sma50 and sma50 > sma200:
        tq_score = 95.0
    elif close > sma50 and close > sma200:
        tq_score = 75.0
    elif close > sma20 and close > sma50:
        tq_score = 65.0
    elif close < sma20 and close < sma50 and close < sma200:
        tq_score = 15.0
    elif close < sma50:
        tq_score = 35.0

    # 6. VOLUME CONFIRMATION
    vol_sma20 = float(calculate_sma(stock_df["volume"], period=20).iloc[-1]) if len(stock_df) >= 20 else volume
    vol_ratio = (volume / vol_sma20) if vol_sma20 > 0 else 1.0
    if vol_ratio >= 1.5:
        vol_score = 90.0
    elif vol_ratio >= 1.2:
        vol_score = 75.0
    elif vol_ratio >= 0.9:
        vol_score = 55.0
    elif vol_ratio >= 0.6:
        vol_score = 40.0
    else:
        vol_score = 25.0

    # 7. VOLATILITY / ATR
    atr_series = calculate_atr(stock_df["high"], stock_df["low"], stock_df["close"], period=14)
    atr_val = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (close * 0.02)
    atr_pct = (atr_val / close) * 100.0
    # Sweet spot for 5-day trading is 1.5% to 3.5% daily ATR
    if 1.5 <= atr_pct <= 3.5:
        volat_score = 85.0
    elif 1.0 <= atr_pct < 1.5:
        volat_score = 70.0
    elif 3.5 < atr_pct <= 5.0:
        volat_score = 50.0
    else:
        volat_score = 30.0  # Extremely low or excessively erratic

    # 8. PRICE STRUCTURE & SUPPORT/RESISTANCE
    sr_zones = calculate_support_resistance_zones(stock_df)
    supports = [z.mid_price for z in sr_zones if hasattr(z, "zone_type") and z.zone_type == "SUPPORT" and z.mid_price < close]
    resistances = [z.mid_price for z in sr_zones if hasattr(z, "zone_type") and z.zone_type == "RESISTANCE" and z.mid_price > close]
    nearest_sup = max(supports) if supports else (close * 0.95)
    nearest_res = min(resistances) if resistances else (close * 1.05)
    dist_sup = (close - nearest_sup) / close if close > nearest_sup else 0.01
    dist_res = (nearest_res - close) / close if nearest_res > close else 0.01
    
    # Structure score: reward proximity to support with ample room to resistance
    struct_score = 50.0
    if dist_res > dist_sup:
        struct_score = min(90.0, 50.0 + (dist_res / dist_sup) * 15.0)
    else:
        struct_score = max(20.0, 50.0 - (dist_sup / dist_res) * 15.0)

    # 9. RISK / REWARD
    raw_rr = dist_res / dist_sup if dist_sup > 0 else 1.0
    if raw_rr >= 2.5:
        rr_score = 95.0
    elif raw_rr >= 1.8:
        rr_score = 80.0
    elif raw_rr >= 1.4:
        rr_score = 65.0
    elif raw_rr >= 1.0:
        rr_score = 45.0
    else:
        rr_score = 20.0

    # 10. MARKET REGIME COMPATIBILITY
    regime_score = 50.0
    if macro_regime:
        r_type = macro_regime.regime
        if r_type == MarketRegime.STRONG_BULLISH:
            regime_score = 90.0 if tq_score >= 60 else 40.0
        elif r_type == MarketRegime.BULLISH:
            regime_score = 80.0 if tq_score >= 50 else 45.0
        elif r_type == MarketRegime.SIDEWAYS:
            regime_score = 50.0
        elif r_type in (MarketRegime.BEARISH, MarketRegime.STRONG_BEARISH):
            regime_score = 25.0  # Headwind for long setups
        elif r_type == MarketRegime.HIGH_VOLATILITY_UNCERTAIN:
            regime_score = 20.0

    raw_metrics = {
        "close": close,
        "rsi_14": round(rsi_val, 1),
        "atr_14": round(atr_val, 2),
        "atr_pct": round(atr_pct, 2),
        "rs_spread_20d": round(rs_spread_20d, 2),
        "sector_spread_20d": round(sector_spread_20d, 2),
        "vol_ratio_20d": round(vol_ratio, 2),
        "raw_rr_ratio": round(raw_rr, 2),
        "nearest_support": round(nearest_sup, 2),
        "nearest_resistance": round(nearest_res, 2),
        "bars_count": bar_count,
    }

    return StockFactorScores(
        symbol=symbol,
        relative_strength=rs_score,
        sector_strength=sector_score,
        momentum=mom_score,
        trend_quality=tq_score,
        volume_confirmation=vol_score,
        volatility=volat_score,
        price_structure=struct_score,
        regime_compatibility=regime_score,
        risk_reward=rr_score,
        data_quality=dq_score,
        raw_metrics=raw_metrics,
    )
