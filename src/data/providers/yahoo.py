"""Yahoo Finance historical data provider adapter for NSE/BSE.

Honest Capability Declaration:
- Free public API via yfinance wrapper.
- Supported Exchanges: NSE (symbol suffix .NS), BSE (symbol suffix .BO).
- Supported Asset Classes: EQUITY, INDEX (e.g. ^NSEI for Nifty 50).
- Timeframes:
  * 1D (Daily): Multi-decade historical depth.
  * 1m (1-Minute): Up to past 7 days maximum (Yahoo server limit).
  * 5m (5-Minute), 15m, 30m, 60m (1-Hour): Up to past 60 days maximum.
- Open Interest: NOT AVAILABLE (Yahoo does not provide Indian F&O open interest).
- Futures/Options contracts: Highly fragmented or unavailable.
- Delays: 15-minute delayed during market hours; end-of-day verified data.
- Redistribution: For personal research only.
"""

from typing import List, Optional
from datetime import datetime, timezone, timedelta, date
import time
import pandas as pd
import yfinance as yf

from src.data.schemas import Timeframe, Exchange, AssetClass, generate_canonical_id
from src.data.providers.base import (
    BaseMarketDataProvider,
    ProviderCapability,
    FetchRequest,
    FetchResult,
    DataFreshness,
    RateLimiter,
)


class YahooFinanceProvider(BaseMarketDataProvider):
    """Adapter fetching free historical equity and index data for Indian markets."""

    def __init__(self, rate_limiter: Optional[RateLimiter] = None):
        from src.data.yahoo_runtime import configure_yahoo_cache
        configure_yahoo_cache()
        super().__init__(rate_limiter=rate_limiter or RateLimiter(calls_per_minute=30))

    @property
    def capability(self) -> ProviderCapability:
        return ProviderCapability(
            provider_id="YFINANCE",
            display_name="Yahoo Finance (NSE / BSE)",
            description="Free historical equity and index data for Indian equities (.NS and .BO suffixes).",
            supported_exchanges=[Exchange.NSE, Exchange.BSE],
            supported_asset_classes=[AssetClass.EQUITY, AssetClass.INDEX],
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
            intraday_history_limit_days=60,
            daily_history_limit_years=30,
            supports_open_interest=False,
            requires_api_key=False,
            free_tier_available=True,
            rate_limit_per_minute=30,
            freshness=DataFreshness.HISTORICAL,
            legal_terms_summary="Free for personal, non-commercial research. Subject to Yahoo Terms of Service.",
            known_limitations=[
                "Intraday 1-minute data is strictly limited by Yahoo to the last 7 calendar days.",
                "Intraday 5m, 15m, 30m, 1h data is strictly limited by Yahoo to the last 60 calendar days.",
                "F&O (Futures & Options) contracts and Open Interest are NOT provided.",
                "Quotes during market hours may be delayed by 15 minutes.",
                "Occasional rate-limiting or anti-scraping blocks from Yahoo IP addresses.",
            ],
        )

    def _map_symbol_and_exchange(self, symbol: str, exchange: Exchange, asset_class: AssetClass) -> str:
        """Map canonical symbol to Yahoo ticker format."""
        clean = symbol.strip().upper()

        # Handle well-known indices
        index_map = {
            "NIFTY": "^NSEI",
            "NIFTY50": "^NSEI",
            "NIFTY 50": "^NSEI",
            "^NSEI": "^NSEI",
            "BANKNIFTY": "^NSEBANK",
            "BANK NIFTY": "^NSEBANK",
            "^NSEBANK": "^NSEBANK",
            "NIFTYNEXT50": "^CRSLDX",
            "NIFTY NEXT 50": "^CRSLDX",
            "^CRSLDX": "^CRSLDX",
            "INDIAVIX": "^INDIAVIX",
            "INDIA VIX": "^INDIAVIX",
            "^INDIAVIX": "^INDIAVIX",
            "NIFTYIT": "^CNXIT",
            "NIFTY IT": "^CNXIT",
            "^CNXIT": "^CNXIT",
            "NIFTYAUTO": "^CNXAUTO",
            "NIFTY AUTO": "^CNXAUTO",
            "^CNXAUTO": "^CNXAUTO",
            "NIFTYPHARMA": "^CNXPHARMA",
            "NIFTY PHARMA": "^CNXPHARMA",
            "^CNXPHARMA": "^CNXPHARMA",
            "NIFTYFMCG": "^CNXFMCG",
            "NIFTY FMCG": "^CNXFMCG",
            "^CNXFMCG": "^CNXFMCG",
            "NIFTYMETAL": "^CNXMETAL",
            "NIFTY METAL": "^CNXMETAL",
            "^CNXMETAL": "^CNXMETAL",
            "NIFTYREALTY": "^CNXREALTY",
            "NIFTY REALTY": "^CNXREALTY",
            "^CNXREALTY": "^CNXREALTY",
            "NIFTYENERGY": "^CNXENERGY",
            "NIFTY ENERGY": "^CNXENERGY",
            "^CNXENERGY": "^CNXENERGY",
            "NIFTYPSUBANK": "^CNXPSUBANK",
            "NIFTY PSU BANK": "^CNXPSUBANK",
            "^CNXPSUBANK": "^CNXPSUBANK",
            "SENSEX": "^BSESN",
            "^BSESN": "^BSESN",
        }
        if clean in index_map:
            return index_map[clean]

        # If already formatted with suffix
        if clean.endswith(".NS") or clean.endswith(".BO") or clean.startswith("^"):
            return clean

        if exchange == Exchange.NSE:
            return f"{clean}.NS"
        elif exchange == Exchange.BSE:
            return f"{clean}.BO"
        return clean

    def _map_timeframe(self, tf: Timeframe) -> str:
        """Map internal Timeframe enum to Yahoo interval string."""
        mapping = {
            Timeframe.M1: "1m",
            Timeframe.M3: "5m",  # Yahoo lacks 3m, will use 5m with warning
            Timeframe.M5: "5m",
            Timeframe.M15: "15m",
            Timeframe.M30: "30m",
            Timeframe.H1: "60m",
            Timeframe.D1: "1d",
            Timeframe.W1: "1wk",
        }
        return mapping.get(tf, "1d")

    def fetch_ohlcv(self, request: FetchRequest, max_retries: int = 3) -> FetchResult:
        """Fetch historical candles with exponential backoff and schema canonicalization."""
        self.validate_request(request)
        ticker_str = self._map_symbol_and_exchange(request.symbol, request.exchange, request.asset_class)
        interval = self._map_timeframe(request.timeframe)
        warnings: List[str] = []

        if request.timeframe == Timeframe.M3:
            warnings.append("Yahoo Finance does not natively support 3-minute bars; fetched 5-minute bars.")

        # Respect intraday limits
        if request.timeframe != Timeframe.D1 and request.timeframe != Timeframe.W1:
            today = date.today()
            if request.timeframe == Timeframe.M1:
                cutoff = today - timedelta(days=7)
                if request.start_date and request.start_date < cutoff:
                    warnings.append(f"1-minute history truncated: Yahoo only provides past 7 days (since {cutoff}).")
            else:
                cutoff = today - timedelta(days=59)
                if request.start_date and request.start_date < cutoff:
                    warnings.append(f"Intraday history truncated: Yahoo only provides past 60 days (since {cutoff}).")

        # Rate throttle
        self.rate_limiter.wait()

        # Format dates
        start_str = request.start_date.strftime("%Y-%m-%d") if request.start_date else None
        end_str = (request.end_date + timedelta(days=1)).strftime("%Y-%m-%d") if request.end_date else None

        df_raw = None
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                tk = yf.Ticker(ticker_str)
                df_raw = tk.history(
                    interval=interval,
                    start=start_str,
                    end=end_str,
                    auto_adjust=False,  # Keep unadjusted prices by default
                    actions=False,
                )
                if df_raw is not None and not df_raw.empty:
                    break
                # If empty on first try, might be rate limit or non-trading day
                time.sleep(1.0 * attempt)
            except Exception as e:
                last_error = e
                time.sleep(2.0 * attempt)

        if df_raw is None or df_raw.empty:
            if last_error:
                raise ConnectionError(f"Failed to fetch data for {ticker_str} after {max_retries} attempts: {last_error}")
            return FetchResult(
                provider_id="YFINANCE",
                symbol=request.symbol.upper(),
                exchange=request.exchange,
                timeframe=request.timeframe,
                asset_class=request.asset_class,
                df=pd.DataFrame(),
                is_synthetic=False,
                record_count=0,
                warnings=warnings + [f"No candles returned for {ticker_str} in range {start_str} to {end_str}."],
            )

        # Standardize columns to lower case canonical schema
        df = df_raw.reset_index()
        col_map = {
            "Date": "timestamp",
            "Datetime": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
        df = df.rename(columns=col_map)

        # Ensure UTC timezone
        if "timestamp" in df.columns:
            ts_series = pd.to_datetime(df["timestamp"])
            if ts_series.dt.tz is None:
                # Daily dates in Yahoo are typically midnight local or naive
                ts_series = ts_series.dt.tz_localize("Asia/Kolkata").dt.tz_convert(timezone.utc)
            else:
                ts_series = ts_series.dt.tz_convert(timezone.utc)
            df["timestamp"] = ts_series

        # Fill canonical metadata
        df["instrument_id"] = generate_canonical_id(
            symbol=request.symbol.upper(),
            exchange=request.exchange,
            asset_class=request.asset_class,
        )
        df["exchange"] = request.exchange.value
        df["symbol"] = request.symbol.upper()
        df["timeframe"] = request.timeframe.value
        df["instrument_type"] = request.asset_class.value
        df["source_provider"] = "YFINANCE"
        df["open_interest"] = None

        # Keep essential columns
        keep_cols = [
            "instrument_id",
            "exchange",
            "symbol",
            "instrument_type",
            "timestamp",
            "timeframe",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "open_interest",
            "source_provider",
        ]
        df = df[[c for c in keep_cols if c in df.columns]]

        # Drop non-finite or empty rows
        df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
        df = df[df["volume"].fillna(0) >= 0]
        df = df.sort_values("timestamp").reset_index(drop=True)

        rec_count = len(df)
        cov_start = df["timestamp"].iloc[0].to_pydatetime() if rec_count > 0 else None
        cov_end = df["timestamp"].iloc[-1].to_pydatetime() if rec_count > 0 else None

        return FetchResult(
            provider_id="YFINANCE",
            symbol=request.symbol.upper(),
            exchange=request.exchange,
            timeframe=request.timeframe,
            asset_class=request.asset_class,
            df=df,
            is_synthetic=False,
            coverage_start=cov_start,
            coverage_end=cov_end,
            record_count=rec_count,
            warnings=warnings,
        )
