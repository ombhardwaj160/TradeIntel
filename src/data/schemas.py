"""
Domain schemas and data contracts for Market Data.
Guarantees schema integrity, timezone consistency, canonical identifiers, and strict validation.
"""

from datetime import datetime, date, timezone
from enum import Enum
import math
from typing import Optional, List, Dict, Any, TypeAlias, Union
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator


class Timeframe(str, Enum):
    M1 = "1m"
    M3 = "3m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    D1 = "1d"
    W1 = "1w"


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    INDEX = "INDEX"
    FUTURES = "FUTURES"
    OPTIONS = "OPTIONS"


class Exchange(str, Enum):
    NSE = "NSE"
    BSE = "BSE"


class OptionType(str, Enum):
    CALL = "CE"
    PUT = "PE"


def generate_canonical_id(
    exchange: Union[str, Exchange],
    symbol: str,
    asset_class: Union[str, AssetClass] = AssetClass.EQUITY,
    underlying: Optional[str] = None,
    expiry_date: Optional[Union[str, date]] = None,
    strike_price: Optional[float] = None,
    option_type: Optional[Union[str, OptionType]] = None,
) -> str:
    """
    Generates unambiguous, stable internal canonical identifier.
    Guarantees strict separation across exchanges, underlying vs derivative, and contract specs.
    Examples:
      - NSE:RELIANCE
      - BSE:RELIANCE
      - NSE:NIFTY50
      - NSE:NIFTY:FUT:2026-10-29
      - NSE:NIFTY:OPT:2026-10-29:25000.0:CE
    """
    exch = exchange.value if isinstance(exchange, Exchange) else str(exchange).upper()
    sym = symbol.strip().upper()
    ac = asset_class.value if isinstance(asset_class, AssetClass) else str(asset_class).upper()

    if ac in (AssetClass.EQUITY.value, AssetClass.INDEX.value):
        return f"{exch}:{sym}"

    und = (underlying or sym).strip().upper()
    exp_str = str(expiry_date) if expiry_date else "UNKNOWN"

    if ac == AssetClass.FUTURES.value:
        return f"{exch}:{und}:FUT:{exp_str}"
    elif ac == AssetClass.OPTIONS.value:
        opt_t = option_type.value if isinstance(option_type, OptionType) else str(option_type or "CE").upper()
        strike_val = f"{float(strike_price):.1f}" if strike_price is not None else "0.0"
        return f"{exch}:{und}:OPT:{exp_str}:{strike_val}:{opt_t}"

    return f"{exch}:{sym}"


class InstrumentMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    name: str = ""
    exchange: Exchange = Exchange.NSE
    asset_class: AssetClass = AssetClass.EQUITY
    lot_size: int = 1
    tick_size: float = 0.05
    strike_price: Optional[float] = None
    expiry_date: Optional[date] = None
    option_type: Optional[OptionType] = None
    underlying: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    is_fno: bool = False
    series: Optional[str] = "EQ"
    is_active: bool = True
    instrument_id: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def populate_instrument_id(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if not data.get("instrument_id"):
                data["instrument_id"] = generate_canonical_id(
                    exchange=data.get("exchange", Exchange.NSE),
                    symbol=data.get("symbol", ""),
                    asset_class=data.get("asset_class", AssetClass.EQUITY),
                    underlying=data.get("underlying"),
                    expiry_date=data.get("expiry_date"),
                    strike_price=data.get("strike_price"),
                    option_type=data.get("option_type"),
                )
        return data


class Candle(BaseModel):
    """
    Lightweight OHLCV model for backward compatibility with Phase 1.
    """
    timestamp: datetime
    open: float = Field(..., gt=0, description="Opening price must be positive")
    high: float = Field(..., gt=0, description="High price must be positive")
    low: float = Field(..., gt=0, description="Low price must be positive")
    close: float = Field(..., gt=0, description="Closing price must be positive")
    volume: float = Field(..., ge=0, description="Volume cannot be negative")
    open_interest: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_price_boundaries(self) -> "Candle":
        # Check finite values
        for field_name in ("open", "high", "low", "close", "volume"):
            val = getattr(self, field_name)
            if not math.isfinite(val):
                raise ValueError(f"{field_name} must be finite (got {val})")

        if self.high < self.low:
            raise ValueError(f"High ({self.high}) cannot be less than Low ({self.low})")
        if self.high < self.open or self.high < self.close:
            raise ValueError(
                f"High ({self.high}) must be >= Open ({self.open}) and Close ({self.close})"
            )
        if self.low > self.open or self.low > self.close:
            raise ValueError(
                f"Low ({self.low}) must be <= Open ({self.open}) and Close ({self.close})"
            )
        return self


class NormalizedCandle(BaseModel):
    """
    Canonical normalized market-data representation with strict timezone
    and exchange-instrument specifications.
    """
    instrument_id: str
    exchange: Exchange
    symbol: str
    instrument_type: AssetClass
    timestamp: datetime  # Must be timezone-aware (UTC at storage boundary)
    timeframe: Timeframe
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    open_interest: Optional[float] = Field(default=None, ge=0)
    bid: Optional[float] = Field(default=None, gt=0)
    ask: Optional[float] = Field(default=None, gt=0)
    source_provider: Optional[str] = "CSV"
    source_timestamp: Optional[datetime] = None

    @field_validator("timestamp")
    @classmethod
    def validate_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError("Candle timestamp must be timezone-aware; naive datetimes are rejected.")
        return v

    @model_validator(mode="after")
    def validate_integrity(self) -> "NormalizedCandle":
        # Check finiteness of numeric fields
        for name in ("open", "high", "low", "close", "volume"):
            val = getattr(self, name)
            if not math.isfinite(val):
                raise ValueError(f"Field {name} must be finite (got {val})")

        if self.open_interest is not None and not math.isfinite(self.open_interest):
            raise ValueError("open_interest must be finite")
        if self.bid is not None and not math.isfinite(self.bid):
            raise ValueError("bid must be finite")
        if self.ask is not None and not math.isfinite(self.ask):
            raise ValueError("ask must be finite")

        if self.high < self.low:
            raise ValueError(f"High ({self.high}) cannot be less than Low ({self.low})")
        if self.high < self.open or self.high < self.close:
            raise ValueError(f"High ({self.high}) must be >= Open ({self.open}) and Close ({self.close})")
        if self.low > self.open or self.low > self.close:
            raise ValueError(f"Low ({self.low}) must be <= Open ({self.open}) and Close ({self.close})")

        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise ValueError(f"Bid ({self.bid}) cannot exceed Ask ({self.ask})")

        return self


# CandleDataFrame type alias for validated OHLCV DataFrames
CandleDataFrame: TypeAlias = pd.DataFrame


class DataFreshnessReport(BaseModel):
    provider: str
    instrument: str
    timeframe: str
    last_successful_update: Optional[datetime] = None
    latest_candle_timestamp: Optional[datetime] = None
    historical_coverage_start: Optional[datetime] = None
    historical_coverage_end: Optional[datetime] = None
    total_candles: int = 0
    missing_candles_count: int = 0
    is_stale: bool = False
    freshness_lag_seconds: float = 0.0
    api_errors: List[str] = Field(default_factory=list)


class DataQualityReport(BaseModel):
    is_valid: bool = True
    total_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    exact_duplicates: int = 0
    conflicting_duplicates: int = 0
    duplicate_timestamps: int = 0
    high_low_violations: int = 0
    negative_or_zero_prices: int = 0
    negative_volume: int = 0
    non_finite_values: int = 0
    chronological_violations: int = 0
    gap_intervals_detected: int = 0
    out_of_session_timestamps: int = 0
    is_synthetic: bool = False
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
