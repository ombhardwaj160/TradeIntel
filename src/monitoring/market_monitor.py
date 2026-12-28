"""
Market Conditions and Macro Regime Monitoring Engine.
Analyzes NIFTY 50, BANK NIFTY, NIFTY NEXT 50, and INDIA VIX to determine:
- Current macro market regime (6 states)
- Plain-language indicator attribution (Price vs SMAs, 20D Return, VIX, ATR%)
- ExpD strategy eligibility status (ELIGIBLE vs DISABLED)
- Market breadth and sector performance
"""

import os
import sys
from datetime import datetime, date
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.indicators import calculate_sma, calculate_atr


class MarketMonitor:
    """Monitors benchmark indices, evaluates macro regimes, and determines ExpD eligibility."""

    def __init__(self, candle_store: Optional[ParquetCandleStore] = None):
        self.candle_store = candle_store or ParquetCandleStore()

    def get_market_overview(self) -> Dict[str, Any]:
        """Provides consolidated market benchmark metrics, regime classification, and ExpD eligibility."""
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        bank_df = self.candle_store.load_candles("NSE:BANKNIFTY", "1d", "NSE")
        next50_df = self.candle_store.load_candles("NSE:NIFTYNEXT50", "1d", "NSE")
        vix_df = self.candle_store.load_candles("NSE:INDIAVIX", "1d", "NSE")

        if nifty_df is None or len(nifty_df) < 50:
            return {
                "status": "DATA_UNAVAILABLE",
                "message": "NIFTY 50 benchmark data unavailable or insufficient.",
                "regime": "HIGH_VOLATILITY_UNCERTAIN",
                "expd_eligible": False,
                "eligibility_reason": "Insufficient benchmark history (<50 bars)",
            }

        last_c = nifty_df.iloc[-1]
        n_close = float(last_c["close"])
        n_prev = float(nifty_df.iloc[-2]["close"]) if len(nifty_df) > 1 else n_close
        n_change_pct = round(((n_close - n_prev) / n_prev) * 100.0, 2)
        freshness_ts = str(last_c["timestamp"])

        # Technical Indicators for NIFTY 50
        sma20 = float(calculate_sma(nifty_df["close"], 20).iloc[-1])
        sma50 = float(calculate_sma(nifty_df["close"], 50).iloc[-1])
        sma200 = float(calculate_sma(nifty_df["close"], 200).iloc[-1]) if len(nifty_df) >= 200 else sma50
        prev_close_20d = float(nifty_df["close"].iloc[-21]) if len(nifty_df) > 20 else n_close
        nifty_20d_ret = round(((n_close - prev_close_20d) / prev_close_20d) * 100.0, 2)

        atr14_s = calculate_atr(nifty_df["high"], nifty_df["low"], nifty_df["close"], 14)
        atr14 = float(atr14_s.iloc[-1]) if not atr14_s.empty else (n_close * 0.01)
        atr_pct = round((atr14 / n_close) * 100.0, 2)

        # Volatility / VIX
        vix_val = 15.0
        vix_change = 0.0
        if vix_df is not None and not vix_df.empty:
            vix_val = round(float(vix_df["close"].iloc[-1]), 2)
            if len(vix_df) > 1:
                vix_prev = float(vix_df["close"].iloc[-2])
                vix_change = round(vix_val - vix_prev, 2)

        # BANK NIFTY confirmation
        bn_close, bn_change_pct, bn_bullish = 0.0, 0.0, False
        if bank_df is not None and len(bank_df) >= 50:
            bn_close = round(float(bank_df["close"].iloc[-1]), 2)
            bn_prev = float(bank_df["close"].iloc[-2]) if len(bank_df) > 1 else bn_close
            bn_change_pct = round(((bn_close - bn_prev) / bn_prev) * 100.0, 2)
            bn_sma50 = float(calculate_sma(bank_df["close"], 50).iloc[-1])
            bn_bullish = bn_close > bn_sma50

        # NIFTY NEXT 50
        next_close, next_change_pct = 0.0, 0.0
        if next50_df is not None and len(next50_df) > 1:
            next_close = round(float(next50_df["close"].iloc[-1]), 2)
            next_prev = float(next50_df["close"].iloc[-2])
            next_change_pct = round(((next_close - next_prev) / next_prev) * 100.0, 2)

        # 6-State Macro Regime Classification & Plain-Language Explanation
        if vix_val >= 22.0 or atr_pct >= 2.2:
            regime = "HIGH_VOLATILITY_UNCERTAIN"
            explanation = f"Elevated market volatility (VIX: {vix_val:.1f}, Daily ATR: {atr_pct:.2f}%). High uncertainty; directional edge reduced."
            expd_eligible = False
            eligibility_reason = "ExpD suppresses signals during high-volatility regimes to avoid whipsaw stops."
        elif n_close > sma20 and sma20 > sma50 and sma50 > sma200 and nifty_20d_ret >= 2.0 and bn_bullish:
            regime = "STRONG_BULLISH"
            explanation = f"Full moving average alignment (Price > SMA20 > SMA50 > SMA200) with strong 20D momentum (+{nifty_20d_ret:.1f}%) and banking sector confirmation."
            expd_eligible = True
            eligibility_reason = "Market exhibits strong macro trend tailwind. ExpD momentum setups eligible."
        elif n_close > sma50 and n_close > sma200 and nifty_20d_ret > 0:
            regime = "BULLISH"
            explanation = f"NIFTY holding above 50-day and 200-day SMAs with positive 20D return (+{nifty_20d_ret:.1f}%)."
            expd_eligible = True
            eligibility_reason = "Intermediate uptrend intact. ExpD momentum setups eligible."
        elif n_close < sma20 and sma20 < sma50 and sma50 < sma200 and nifty_20d_ret <= -2.5:
            regime = "STRONG_BEARISH"
            explanation = f"Full downward moving average cascading (Price < SMA20 < SMA50 < SMA200) with severe 20D drawdown ({nifty_20d_ret:.1f}%)."
            expd_eligible = False
            eligibility_reason = "ExpD strictly prohibits long entries during bear markets to preserve capital."
        elif n_close < sma50 and n_close < sma200:
            regime = "BEARISH"
            explanation = f"NIFTY trading below both intermediate (SMA50) and long-term (SMA200) trend lines."
            expd_eligible = False
            eligibility_reason = "ExpD disabled: Macro downtrend headwind. Long setups suppressed."
        else:
            regime = "SIDEWAYS"
            explanation = f"Range-bound consolidation around key moving averages (20D return: {nifty_20d_ret:+.1f}%, VIX: {vix_val:.1f})."
            expd_eligible = False
            eligibility_reason = "ExpD blocks signals during sideways markets to prevent transaction cost churn."

        return {
            "status": "ACTIVE",
            "freshness_timestamp": freshness_ts,
            "data_mode": "Historical EOD (NSE Genuine)",
            "nifty": {
                "close": n_close, "change_pct": n_change_pct, "sma20": round(sma20, 2),
                "sma50": round(sma50, 2), "sma200": round(sma200, 2), "ret_20d_pct": nifty_20d_ret,
                "atr_pct": atr_pct,
            },
            "banknifty": {"close": bn_close, "change_pct": bn_change_pct, "bullish": bn_bullish},
            "next50": {"close": next_close, "change_pct": next_change_pct},
            "vix": {"level": vix_val, "change": vix_change},
            "regime": regime,
            "regime_explanation": explanation,
            "expd_eligible": expd_eligible,
            "eligibility_reason": eligibility_reason,
        }

    def get_market_breadth(self, universe_symbols: Optional[List[str]] = None) -> Dict[str, Any]:
        """Evaluates percentage of universe stocks above SMA20, SMA50, and 20-day gainers."""
        if universe_symbols is None:
            universe_symbols = [
                "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
                "ITC", "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "BAJFINANCE",
                "M&M", "SUNPHARMA", "TATASTEEL", "NTPC", "POWERGRID", "ASIANPAINT"
            ]

        above_sma20 = 0
        above_sma50 = 0
        positive_20d = 0
        total = 0

        for s in universe_symbols:
            df = self.candle_store.load_candles(f"NSE:{s}", "1d", "NSE")
            if df is not None and len(df) >= 50:
                c = float(df["close"].iloc[-1])
                s20 = float(calculate_sma(df["close"], 20).iloc[-1])
                s50 = float(calculate_sma(df["close"], 50).iloc[-1])
                p20 = float(df["close"].iloc[-21]) if len(df) > 20 else c

                if c > s20: above_sma20 += 1
                if c > s50: above_sma50 += 1
                if c > p20: positive_20d += 1
                total += 1

        if total == 0:
            return {"breadth_pct_above_sma50": 50.0, "breadth_pct_above_sma20": 50.0, "breadth_positive_20d_pct": 50.0}

        return {
            "total_analyzed": total,
            "breadth_pct_above_sma20": round((above_sma20 / total) * 100.0, 1),
            "breadth_pct_above_sma50": round((above_sma50 / total) * 100.0, 1),
            "breadth_positive_20d_pct": round((positive_20d / total) * 100.0, 1),
        }
