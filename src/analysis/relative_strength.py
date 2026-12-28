"""
Benchmark and Sector-Relative Strength Analysis Engine.
Calculates stock-versus-benchmark and stock-versus-sector momentum and volatility
using strictly validated genuine historical market data.
"""

from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from src.data.instrument_registry import InstrumentRegistry
from src.data.schemas import generate_canonical_id, Exchange, AssetClass


class RelativeStrengthAnalyzer:
    """
    Computes comparative performance, momentum spreads, and volatility
    relative to genuine benchmarks and sector indices.
    """

    def __init__(self, candle_store: ParquetCandleStore, registry: InstrumentRegistry):
        self.candle_store = candle_store
        self.registry = registry

        # Sector to index mapping
        self.sector_index_map = {
            "Information Technology": "NSE:NIFTYIT",
            "Automobile": "NSE:NIFTYAUTO",
            "Healthcare": "NSE:NIFTYPHARMA",
            "Consumer Staples": "NSE:NIFTYFMCG",
            "Materials": "NSE:NIFTYMETAL",
            "Real Estate": "NSE:NIFTYREALTY",
            "Energy": "NSE:NIFTYENERGY",
            "Financial Services": "NSE:BANKNIFTY",  # NIFTY Bank serves as sector proxy
            "Utilities": "NSE:NIFTYENERGY",       # Power/Utilities proxy
            "Telecommunication": "NSE:NIFTY50",   # Broad market proxy
            "Industrials": "NSE:NIFTY50",         # Broad market proxy
            "Consumer Discretionary": "NSE:NIFTYAUTO", # Auto/Discretionary proxy
        }

    def compute_relative_strength(
        self,
        symbol: str,
        windows: List[int] = [20, 50, 200],
    ) -> Dict[str, Any]:
        """
        Calculates return spreads and relative strength ratios for a stock
        against NIFTY 50 and its respective sector index.
        """
        inst_id = f"NSE:{symbol.upper()}"
        stock_meta = self.registry.get_instrument(inst_id)
        if not stock_meta:
            raise ValueError(f"Instrument {inst_id} not registered in instrument registry.")

        stock_df = self.candle_store.load_candles(inst_id, "1d", "NSE")
        if stock_df is None or stock_df.empty:
            raise ValueError(f"No historical daily candles found for {inst_id}.")

        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        if nifty_df is None or nifty_df.empty:
            raise ValueError("Genuine NIFTY 50 benchmark data is missing.")

        # Determine sector index
        sector_name = stock_meta.sector or "Broad Market"
        sector_id = self.sector_index_map.get(sector_name, "NSE:NIFTY50")
        sector_df = self.candle_store.load_candles(sector_id, "1d", "NSE")

        # Align series by timestamp date
        stock_series = stock_df.set_index(pd.to_datetime(stock_df["timestamp"]).dt.date)["close"]
        nifty_series = nifty_df.set_index(pd.to_datetime(nifty_df["timestamp"]).dt.date)["close"]
        sector_series = sector_df.set_index(pd.to_datetime(sector_df["timestamp"]).dt.date)["close"] if sector_df is not None else nifty_series

        aligned = pd.DataFrame({
            "stock": stock_series,
            "nifty": nifty_series,
            "sector": sector_series,
        }).dropna()

        if len(aligned) < max(windows):
            raise ValueError(f"Insufficient aligned history ({len(aligned)} bars) for window {max(windows)}.")

        results = {
            "symbol": symbol.upper(),
            "sector": sector_name,
            "sector_index": sector_id,
            "latest_date": str(aligned.index[-1]),
            "benchmark_rs": {},
            "sector_rs": {},
            "volatility": {},
        }

        # Calculate momentum and returns over windows
        for w in windows:
            stock_ret = (aligned["stock"].iloc[-1] / aligned["stock"].iloc[-w] - 1.0) * 100.0
            nifty_ret = (aligned["nifty"].iloc[-1] / aligned["nifty"].iloc[-w] - 1.0) * 100.0
            sector_ret = (aligned["sector"].iloc[-1] / aligned["sector"].iloc[-w] - 1.0) * 100.0

            results["benchmark_rs"][f"{w}d"] = {
                "stock_return_pct": round(stock_ret, 2),
                "nifty_return_pct": round(nifty_ret, 2),
                "alpha_spread_pct": round(stock_ret - nifty_ret, 2),
                "rs_ratio": round(stock_ret / (nifty_ret + 1e-6), 2) if nifty_ret != 0 else 1.0,
            }

            results["sector_rs"][f"{w}d"] = {
                "stock_return_pct": round(stock_ret, 2),
                "sector_return_pct": round(sector_ret, 2),
                "alpha_spread_pct": round(stock_ret - sector_ret, 2),
                "rs_ratio": round(stock_ret / (sector_ret + 1e-6), 2) if sector_ret != 0 else 1.0,
            }

        # 20-day annualized volatility
        stock_vol_20d = float(aligned["stock"].pct_change().tail(20).std() * np.sqrt(252) * 100.0)
        nifty_vol_20d = float(aligned["nifty"].pct_change().tail(20).std() * np.sqrt(252) * 100.0)
        sector_vol_20d = float(aligned["sector"].pct_change().tail(20).std() * np.sqrt(252) * 100.0)

        results["volatility"] = {
            "stock_ann_vol_20d_pct": round(stock_vol_20d, 2),
            "nifty_ann_vol_20d_pct": round(nifty_vol_20d, 2),
            "sector_ann_vol_20d_pct": round(sector_vol_20d, 2),
            "beta_to_nifty_20d": round(stock_vol_20d / (nifty_vol_20d + 1e-6), 2),
        }

        return results
