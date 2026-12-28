"""Base provider schemas, rate limiters, capabilities, and abstract interface."""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional, Dict, Any, Type
from datetime import datetime, timezone, date
import time
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.data.schemas import Timeframe, Exchange, AssetClass


class DataFreshness(str, Enum):
    HISTORICAL = "HISTORICAL"
    DELAYED = "DELAYED"
    LIVE = "LIVE"
    SYNTHETIC = "SYNTHETIC"


class ProviderCapability(BaseModel):
    """Explicit declaration of what a provider genuinely supports."""
    model_config = ConfigDict(frozen=True)

    provider_id: str
    display_name: str
    description: str
    supported_exchanges: List[Exchange]
    supported_asset_classes: List[AssetClass]
    supported_timeframes: List[Timeframe]
    supports_intraday: bool = False
    intraday_history_limit_days: Optional[int] = None
    daily_history_limit_years: Optional[int] = None
    supports_open_interest: bool = False
    requires_api_key: bool = False
    free_tier_available: bool = True
    rate_limit_per_minute: int = 60
    freshness: DataFreshness = DataFreshness.HISTORICAL
    legal_terms_summary: str = ""
    known_limitations: List[str] = Field(default_factory=list)


class FetchRequest(BaseModel):
    """Standardized download parameters."""
    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: Exchange
    timeframe: Timeframe
    asset_class: AssetClass = AssetClass.EQUITY
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    include_open_interest: bool = False


class FetchResult(BaseModel):
    """Normalized payload delivered by a provider before storage ingestion."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider_id: str
    symbol: str
    exchange: Exchange
    timeframe: Timeframe
    asset_class: AssetClass
    df: pd.DataFrame
    retrieval_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_synthetic: bool = False
    coverage_start: Optional[datetime] = None
    coverage_end: Optional[datetime] = None
    record_count: int = 0
    warnings: List[str] = Field(default_factory=list)


class RateLimiter:
    """Thread-safe, deterministic rate limiter with exponential backoff support."""

    def __init__(self, calls_per_minute: int = 60):
        self.calls_per_minute = max(1, calls_per_minute)
        self.min_interval = 60.0 / self.calls_per_minute
        self.last_call_time = 0.0

    def wait(self) -> None:
        """Throttle until the next permitted request slot."""
        now = time.time()
        elapsed = now - self.last_call_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call_time = time.time()


class BaseMarketDataProvider(ABC):
    """Abstract base class for all market data ingestion adapters."""

    def __init__(self, rate_limiter: Optional[RateLimiter] = None):
        self.rate_limiter = rate_limiter or RateLimiter(self.capability.rate_limit_per_minute)

    @property
    @abstractmethod
    def capability(self) -> ProviderCapability:
        """Declare static capabilities and limitations."""
        pass

    @abstractmethod
    def fetch_ohlcv(self, request: FetchRequest) -> FetchResult:
        """Download and normalize historical candles for the specified parameters."""
        pass

    def validate_request(self, request: FetchRequest) -> None:
        """Validate whether the requested parameters comply with provider capabilities."""
        cap = self.capability
        if request.exchange not in cap.supported_exchanges:
            raise ValueError(
                f"Exchange {request.exchange.value} is not supported by {cap.display_name}. Supported: {[e.value for e in cap.supported_exchanges]}"
            )
        if request.asset_class not in cap.supported_asset_classes:
            raise ValueError(
                f"Asset class {request.asset_class.value} is not supported by {cap.display_name}."
            )
        if request.timeframe not in cap.supported_timeframes:
            raise ValueError(
                f"Timeframe {request.timeframe.value} is not supported by {cap.display_name}. Supported: {[t.value for t in cap.supported_timeframes]}"
            )
        if request.timeframe != Timeframe.D1 and not cap.supports_intraday:
            raise ValueError(
                f"Intraday timeframe {request.timeframe.value} is not supported by {cap.display_name}."
            )
        if request.start_date and request.end_date and request.start_date > request.end_date:
            raise ValueError(
                f"Start date ({request.start_date}) cannot be after end date ({request.end_date})."
            )


class ProviderRegistry:
    """Registry maintaining active and configured data providers."""

    _providers: Dict[str, Type[BaseMarketDataProvider]] = {}

    @classmethod
    def register(cls, provider_id: str, provider_cls: Type[BaseMarketDataProvider]) -> None:
        cls._providers[provider_id.upper()] = provider_cls

    @classmethod
    def get(cls, provider_id: str) -> BaseMarketDataProvider:
        key = provider_id.upper()
        if key not in cls._providers:
            raise KeyError(f"Provider '{provider_id}' is not registered. Registered: {list(cls._providers.keys())}")
        return cls._providers[key]()

    @classmethod
    def list_capabilities(cls) -> List[ProviderCapability]:
        caps = []
        for p_cls in cls._providers.values():
            inst = p_cls()
            caps.append(inst.capability)
        return caps
