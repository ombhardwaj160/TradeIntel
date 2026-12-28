"""Mock market data provider for deterministic testing and offline simulation.

Explicitly marks all output as SYNTHETIC. Never masquerades as genuine exchange data.
"""

from typing import List, Optional
from datetime import datetime, timezone, timedelta, date
import numpy as np
import pandas as pd

from src.data.schemas import Timeframe, Exchange, AssetClass, generate_canonical_id
from src.data.providers.base import (
    BaseMarketDataProvider,
    ProviderCapability,
    FetchRequest,
    FetchResult,
    DataFreshness,
    RateLimiter,
)


class MockSyntheticProvider(BaseMarketDataProvider):
    """Generates deterministic synthetic OHLCV data for offline unit tests and safety verifications."""

    def __init__(self, rate_limiter: Optional[RateLimiter] = None):
        super().__init__(rate_limiter=rate_limiter or RateLimiter(calls_per_minute=600))

    @property
    def capability(self) -> ProviderCapability:
        return ProviderCapability(
            provider_id="MOCK_SYNTHETIC",
            display_name="Mock Synthetic Provider (Offline Test Only)",
            description="Generates deterministic synthetic candles for automated testing and algorithm verification.",
            supported_exchanges=[Exchange.NSE, Exchange.BSE],
            supported_asset_classes=[AssetClass.EQUITY, AssetClass.INDEX, AssetClass.FUTURES, AssetClass.OPTIONS],
            supported_timeframes=[
                Timeframe.M1,
                Timeframe.M5,
                Timeframe.M15,
                Timeframe.M30,
                Timeframe.H1,
                Timeframe.D1,
                Timeframe.W1,
            ],
            supports_intraday=True,
            intraday_history_limit_days=365,
            daily_history_limit_years=10,
            supports_open_interest=True,
            requires_api_key=False,
            free_tier_available=True,
            rate_limit_per_minute=600,
            freshness=DataFreshness.SYNTHETIC,
            legal_terms_summary="Internal algorithmic simulation. Not real exchange data.",
            known_limitations=[
                "ALL DATA IS SYNTHETIC AND ALGORITHMICALLY GENERATED.",
                "DO NOT USE FOR ACTUAL LIVE TRADING OR ALPHA EVALUATION.",
            ],
        )

    def fetch_ohlcv(self, request: FetchRequest) -> FetchResult:
        self.validate_request(request)

        start = request.start_date or (date.today() - timedelta(days=30))
        end = request.end_date or date.today()

        days = (end - start).days + 1
        num_bars = max(5, days)

        # Seed based on symbol for determinism
        seed = sum(ord(c) for c in request.symbol) % 10000
        np.random.seed(seed)

        base_ts = datetime(start.year, start.month, start.day, 9, 15, tzinfo=timezone.utc)
        step = timedelta(days=1) if request.timeframe == Timeframe.D1 else timedelta(minutes=5)

        records = []
        curr_price = 1000.0

        for i in range(num_bars):
            ts = base_ts + (i * step)
            ret = np.random.normal(0.001, 0.015)
            open_p = curr_price
            close_p = open_p * (1.0 + ret)
            high_p = max(open_p, close_p) * (1.0 + abs(np.random.normal(0.002, 0.005)))
            low_p = min(open_p, close_p) * (1.0 - abs(np.random.normal(0.002, 0.005)))
            vol = float(np.random.randint(1000, 50000))
            oi = float(np.random.randint(5000, 20000)) if request.include_open_interest else None

            curr_price = close_p
            records.append({
                "instrument_id": generate_canonical_id(request.symbol, request.exchange, request.asset_class),
                "exchange": request.exchange.value,
                "symbol": request.symbol.upper(),
                "instrument_type": request.asset_class.value,
                "timestamp": ts,
                "timeframe": request.timeframe.value,
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": vol,
                "open_interest": oi,
                "source_provider": "MOCK_SYNTHETIC",
            })

        df = pd.DataFrame(records)
        cov_start = df["timestamp"].iloc[0].to_pydatetime() if len(df) > 0 else None
        cov_end = df["timestamp"].iloc[-1].to_pydatetime() if len(df) > 0 else None

        return FetchResult(
            provider_id="MOCK_SYNTHETIC",
            symbol=request.symbol.upper(),
            exchange=request.exchange,
            timeframe=request.timeframe,
            asset_class=request.asset_class,
            df=df,
            is_synthetic=True,
            coverage_start=cov_start,
            coverage_end=cov_end,
            record_count=len(df),
            warnings=["SYNTHETIC DATA: Generated offline for automated testing only."],
        )
