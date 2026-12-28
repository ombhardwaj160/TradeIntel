"""Market data provider package exports and default provider registrations."""

from src.data.providers.base import (
    DataFreshness,
    ProviderCapability,
    FetchRequest,
    FetchResult,
    RateLimiter,
    BaseMarketDataProvider,
    ProviderRegistry,
)
from src.data.providers.yahoo import YahooFinanceProvider
from src.data.providers.mock_provider import MockSyntheticProvider

# Auto-register core providers in the registry
ProviderRegistry.register("YFINANCE", YahooFinanceProvider)
ProviderRegistry.register("MOCK_SYNTHETIC", MockSyntheticProvider)

__all__ = [
    "DataFreshness",
    "ProviderCapability",
    "FetchRequest",
    "FetchResult",
    "RateLimiter",
    "BaseMarketDataProvider",
    "ProviderRegistry",
    "YahooFinanceProvider",
    "MockSyntheticProvider",
]
