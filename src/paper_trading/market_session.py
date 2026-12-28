"""Market session and data freshness evaluation service.

Handles:
- Indian market hours (NSE/BSE regular session: 09:15 to 15:30 IST, Monday-Friday).
- Data freshness status determination (FRESH, DELAYED, HISTORICAL_ONLY, STALE, MISSING, SYNTHETIC).
- Candle completion checking (e.g. daily bar complete only after 15:30 IST on the trading day).
- Guardrails for prediction eligibility (suppressing stale, incomplete, malformed, or synthetic data).
"""

from enum import Enum
from typing import Tuple, List, Optional
from datetime import datetime, time, date, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.data.schemas import Timeframe, Exchange


IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")

# Standard NSE regular trading session
NSE_SESSION_OPEN = time(9, 15)
NSE_SESSION_CLOSE = time(15, 30)
NSE_TRADING_WEEKDAYS = {0, 1, 2, 3, 4}  # Mon-Fri

# Standard documented NSE holidays (sample fixed list for current years, expandable)
KNOWN_NSE_HOLIDAYS = {
    date(2025, 1, 26),  # Republic Day
    date(2025, 3, 14),  # Holi
    date(2025, 3, 31),  # Id-Ul-Fitr
    date(2025, 4, 14),  # Dr. Ambedkar Jayanti
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 1),   # Maharashtra Day
    date(2025, 8, 15),  # Independence Day
    date(2025, 8, 27),  # Ganesh Chaturthi
    date(2025, 10, 2),  # Mahatma Gandhi Jayanti
    date(2025, 10, 21), # Diwali Laxmi Pujan
    date(2025, 10, 22), # Diwali Balipratipada
    date(2025, 11, 5),  # Guru Nanak Jayanti
    date(2025, 12, 25), # Christmas
    date(2026, 1, 26),  # Republic Day
    date(2026, 3, 3),   # Holi
    date(2026, 4, 3),   # Good Friday
    date(2026, 4, 14),  # Dr. Ambedkar Jayanti
    date(2026, 5, 1),   # Maharashtra Day
    date(2026, 8, 15),  # Independence Day
    date(2026, 10, 2),  # Mahatma Gandhi Jayanti
    date(2026, 11, 8),  # Diwali
    date(2026, 12, 25), # Christmas
}


class FreshnessStatus(str, Enum):
    FRESH = "FRESH"
    DELAYED = "DELAYED"
    HISTORICAL_ONLY = "HISTORICAL_ONLY"
    STALE = "STALE"
    MISSING = "MISSING"
    SYNTHETIC = "SYNTHETIC"


class MarketSessionState(BaseModel):
    """Evaluation of the current Indian market session and candle freshness."""
    model_config = ConfigDict(frozen=True)

    evaluated_at: datetime
    is_trading_day: bool
    is_session_open: bool
    last_retrieval_timestamp: Optional[datetime] = None
    latest_candle_timestamp: Optional[datetime] = None
    is_latest_candle_complete: bool
    freshness_status: FreshnessStatus
    expected_next_update: Optional[datetime] = None
    missing_observations_detected: bool = False
    provider_id: str = "UNKNOWN"
    notes: List[str] = Field(default_factory=list)


def is_nse_trading_day(target_date: date) -> bool:
    """Check if target_date falls on a standard Monday-Friday non-holiday."""
    if target_date.weekday() not in NSE_TRADING_WEEKDAYS:
        return False
    if target_date in KNOWN_NSE_HOLIDAYS:
        return False
    return True


def get_previous_trading_day(ref_date: date) -> date:
    """Find the most recent past trading day preceding ref_date."""
    d = ref_date - timedelta(days=1)
    while not is_nse_trading_day(d):
        d -= timedelta(days=1)
    return d


def get_next_trading_day(ref_date: date) -> date:
    """Find the next upcoming trading day after ref_date."""
    d = ref_date + timedelta(days=1)
    while not is_nse_trading_day(d):
        d += timedelta(days=1)
    return d


def evaluate_market_freshness(
    candles_df: pd.DataFrame,
    timeframe: Timeframe = Timeframe.D1,
    is_synthetic: bool = False,
    provider_id: str = "YFINANCE",
    last_retrieval_time: Optional[datetime] = None,
    evaluation_time: Optional[datetime] = None,
) -> MarketSessionState:
    """Evaluate market freshness, session status, and candle completeness.
    
    All evaluations are conducted in Asia/Kolkata timezone.
    """
    now_ist = (evaluation_time or datetime.now(timezone.utc)).astimezone(IST)
    today = now_ist.date()
    current_time = now_ist.time()

    is_trade_day = is_nse_trading_day(today)
    is_open = is_trade_day and (NSE_SESSION_OPEN <= current_time <= NSE_SESSION_CLOSE)

    notes: List[str] = []

    # 1. Check synthetic flag first
    if is_synthetic:
        return MarketSessionState(
            evaluated_at=now_ist,
            is_trading_day=is_trade_day,
            is_session_open=is_open,
            last_retrieval_timestamp=last_retrieval_time,
            latest_candle_timestamp=None,
            is_latest_candle_complete=False,
            freshness_status=FreshnessStatus.SYNTHETIC,
            notes=["Dataset is synthetic test fixture. Ineligible for live paper-trading evaluation."],
        )

    # 2. Check empty DataFrame
    if candles_df.empty or "timestamp" not in candles_df.columns:
        return MarketSessionState(
            evaluated_at=now_ist,
            is_trading_day=is_trade_day,
            is_session_open=is_open,
            last_retrieval_timestamp=last_retrieval_time,
            latest_candle_timestamp=None,
            is_latest_candle_complete=False,
            freshness_status=FreshnessStatus.MISSING,
            notes=["No candle observations available."],
        )

    # Latest candle timestamp in IST
    latest_ts_raw = candles_df["timestamp"].iloc[-1]
    if isinstance(latest_ts_raw, str):
        latest_ts = pd.to_datetime(latest_ts_raw)
    else:
        latest_ts = latest_ts_raw

    if latest_ts.tzinfo is None:
        latest_ts = latest_ts.replace(tzinfo=timezone.utc).astimezone(IST)
    else:
        latest_ts = latest_ts.astimezone(IST)

    latest_date = latest_ts.date()

    # 3. Completeness check
    # For Daily candles:
    # A bar dated `today` is only complete if `now_ist` is past 15:30 IST.
    # If latest_date < today, that past day is complete.
    is_complete = True
    if timeframe == Timeframe.D1:
        if latest_date > today:
            # Future-dated bar anomaly
            notes.append(f"Latest candle timestamp ({latest_date}) is in the future relative to current session ({today}).")
            is_complete = False
        elif latest_date == today:
            if current_time < NSE_SESSION_CLOSE:
                is_complete = False
                notes.append("Current session is still active or pre-market. Daily bar is partial/incomplete.")
            else:
                is_complete = True
        else:
            is_complete = True

    # Expected latest completed trading day
    if is_trade_day and current_time >= NSE_SESSION_CLOSE:
        expected_completed_day = today
    elif is_trade_day and current_time < NSE_SESSION_CLOSE:
        expected_completed_day = get_previous_trading_day(today)
    else:
        # Weekend or holiday: most recent past trading day
        expected_completed_day = get_previous_trading_day(today)

    # 4. Freshness determination
    if latest_date == expected_completed_day and is_complete:
        status = FreshnessStatus.FRESH
    elif latest_date == today and not is_complete:
        status = FreshnessStatus.DELAYED if provider_id == "YFINANCE" else FreshnessStatus.HISTORICAL_ONLY
    elif latest_date < expected_completed_day:
        # Check gap distance
        days_lag = (expected_completed_day - latest_date).days
        if days_lag <= 3 and not is_trade_day:
            # Weekend lag is normal
            status = FreshnessStatus.HISTORICAL_ONLY
        else:
            status = FreshnessStatus.STALE
            notes.append(f"Data is stale: latest candle is from {latest_date}, expected {expected_completed_day}.")
    else:
        status = FreshnessStatus.HISTORICAL_ONLY

    # Next expected update
    if is_trade_day and current_time < NSE_SESSION_CLOSE:
        next_update_date = today
    else:
        next_update_date = get_next_trading_day(today)
    expected_next = datetime.combine(next_update_date, NSE_SESSION_CLOSE, tzinfo=IST)

    return MarketSessionState(
        evaluated_at=now_ist,
        is_trading_day=is_trade_day,
        is_session_open=is_open,
        last_retrieval_timestamp=last_retrieval_time or now_ist,
        latest_candle_timestamp=latest_ts,
        is_latest_candle_complete=is_complete,
        freshness_status=status,
        expected_next_update=expected_next,
        missing_observations_detected=(status == FreshnessStatus.STALE),
        provider_id=provider_id,
        notes=notes,
    )


def can_safely_generate_prediction(session_state: MarketSessionState) -> Tuple[bool, List[str]]:
    """Determine whether an actionable prediction signal may be generated.
    
    Guarantees:
    - Rejects synthetic data.
    - Rejects incomplete candles (e.g. intraday daily bar before 15:30 close).
    - Rejects stale or missing observations.
    """
    reasons: List[str] = []

    if session_state.freshness_status == FreshnessStatus.SYNTHETIC:
        reasons.append("Rejected: Cannot generate paper signals from synthetic market data.")

    if session_state.freshness_status == FreshnessStatus.MISSING:
        reasons.append("Rejected: Missing candle data.")

    if session_state.freshness_status == FreshnessStatus.STALE:
        reasons.append("Rejected: Market data is stale. Sync genuine historical data before evaluating.")

    if not session_state.is_latest_candle_complete:
        reasons.append("Rejected: Latest bar is incomplete. Signals require completed session close.")

    return (len(reasons) == 0, reasons)
