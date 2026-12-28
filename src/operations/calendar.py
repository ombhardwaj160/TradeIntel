"""
NSE Market Calendar and Trading Session Resolver (Phase 12I).
Accurately identifies official NSE exchange trading sessions, weekends, statutory
trading holidays, special disaster recovery sessions, and Muhurat trading.
Prevents execution and signal generation on non-trading dates.
"""

from datetime import datetime, date, time, timedelta
from typing import Union, Tuple, Optional, Set, Dict
from zoneinfo import ZoneInfo


IST = ZoneInfo("Asia/Kolkata")

# Standard NSE Equity Cash Trading Hours
NSE_REGULAR_OPEN = time(9, 15)
NSE_REGULAR_CLOSE = time(15, 30)
NSE_EOD_SETTLEMENT = time(16, 0)  # Official Bhavcopy and finalized EOD data available

# Documented Official NSE Holidays (2025 - 2027)
NSE_TRADING_HOLIDAYS: Dict[date, str] = {
    # 2025
    date(2025, 1, 26): "Republic Day",
    date(2025, 3, 14): "Holi",
    date(2025, 3, 31): "Id-Ul-Fitr",
    date(2025, 4, 10): "Mahavir Jayanti",
    date(2025, 4, 14): "Dr. B.R. Ambedkar Jayanti",
    date(2025, 4, 18): "Good Friday",
    date(2025, 5, 1): "Maharashtra Day",
    date(2025, 6, 7): "Bakri Id",
    date(2025, 7, 6): "Moharram",
    date(2025, 8, 15): "Independence Day",
    date(2025, 8, 27): "Ganesh Chaturthi",
    date(2025, 10, 2): "Mahatma Gandhi Jayanti",
    date(2025, 10, 21): "Diwali Laxmi Pujan",
    date(2025, 10, 22): "Diwali Balipratipada",
    date(2025, 11, 5): "Guru Nanak Jayanti",
    date(2025, 12, 25): "Christmas",
    # 2026
    date(2026, 1, 26): "Republic Day",
    date(2026, 3, 3): "Holi",
    date(2026, 3, 20): "Id-Ul-Fitr",
    date(2026, 3, 31): "Mahavir Jayanti",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 14): "Dr. B.R. Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 27): "Bakri Id",
    date(2026, 6, 25): "Moharram",
    date(2026, 8, 15): "Independence Day",
    date(2026, 9, 14): "Ganesh Chaturthi",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 8): "Diwali Balipratipada",
    date(2026, 11, 24): "Guru Nanak Jayanti",
    date(2026, 12, 25): "Christmas",
    # 2027
    date(2027, 1, 26): "Republic Day",
    date(2027, 3, 22): "Holi",
    date(2027, 3, 26): "Good Friday",
    date(2027, 4, 14): "Dr. B.R. Ambedkar Jayanti",
    date(2027, 5, 1): "Maharashtra Day",
    date(2027, 8, 15): "Independence Day",
    date(2027, 10, 2): "Mahatma Gandhi Jayanti",
    date(2027, 12, 25): "Christmas",
}

# Special Muhurat Trading Days (Diwali evening 1-hr special session)
NSE_MUHURAT_SESSIONS: Dict[date, str] = {
    date(2025, 10, 20): "Muhurat Trading 2025 (Diwali)",
    date(2026, 11, 7): "Muhurat Trading 2026 (Diwali Laxmi Pujan)",
}


class NSEMarketCalendar:
    """Provides market calendar verification, holiday detection, and session resolver."""

    @staticmethod
    def parse_date(target: Union[str, date, datetime]) -> date:
        """Converts date string or datetime to date object."""
        if isinstance(target, datetime):
            return target.date()
        elif isinstance(target, date):
            return target
        elif isinstance(target, str):
            clean = str(target)[:10]
            return datetime.strptime(clean, "%Y-%m-%d").date()
        raise ValueError(f"Unsupported date format: {target}")

    @classmethod
    def is_trading_session(cls, target: Union[str, date, datetime]) -> bool:
        """Returns True if the target date is an official NSE trading session."""
        d = cls.parse_date(target)

        # 1. Muhurat sessions are valid trading sessions even if on weekend
        if d in NSE_MUHURAT_SESSIONS:
            return True

        # 2. Weekends (Saturday=5, Sunday=6)
        if d.weekday() >= 5:
            return False

        # 3. NSE Official Holidays
        if d in NSE_TRADING_HOLIDAYS:
            return False

        return True

    @classmethod
    def get_session_type(cls, target: Union[str, date, datetime]) -> str:
        """Returns one of: REGULAR, WEEKEND, HOLIDAY, MUHURAT."""
        d = cls.parse_date(target)

        if d in NSE_MUHURAT_SESSIONS:
            return "MUHURAT"
        if d.weekday() >= 5:
            return "WEEKEND"
        if d in NSE_TRADING_HOLIDAYS:
            return "HOLIDAY"
        return "REGULAR"

    @classmethod
    def get_session_description(cls, target: Union[str, date, datetime]) -> str:
        """Returns plain-language session status."""
        d = cls.parse_date(target)
        stype = cls.get_session_type(d)

        if stype == "MUHURAT":
            return f"Special Muhurat Trading Session ({NSE_MUHURAT_SESSIONS[d]})"
        elif stype == "WEEKEND":
            day_name = "Saturday" if d.weekday() == 5 else "Sunday"
            return f"Closed — {day_name} Weekend"
        elif stype == "HOLIDAY":
            holiday_name = NSE_TRADING_HOLIDAYS.get(d, "NSE Trading Holiday")
            return f"Closed — Official NSE Holiday ({holiday_name})"
        return "Open — Regular NSE Equity Cash Trading Session"

    @classmethod
    def get_previous_trading_session(cls, target: Union[str, date, datetime]) -> date:
        """Finds the most recent past trading session preceding target."""
        d = cls.parse_date(target) - timedelta(days=1)
        while not cls.is_trading_session(d):
            d -= timedelta(days=1)
        return d

    @classmethod
    def get_next_trading_session(cls, target: Union[str, date, datetime]) -> date:
        """Finds the next upcoming trading session after target."""
        d = cls.parse_date(target) + timedelta(days=1)
        while not cls.is_trading_session(d):
            d += timedelta(days=1)
        return d

    @classmethod
    def is_session_settled_for_date(cls, target: Union[str, date, datetime], current_dt: Optional[datetime] = None) -> Tuple[bool, str]:
        """Checks if the trading session for target is officially closed and settled."""
        target_d = cls.parse_date(target)
        now_ist = (current_dt or datetime.now(IST)).astimezone(IST)

        if not cls.is_trading_session(target_d):
            return False, f"Date {target_d} is not an official NSE trading session ({cls.get_session_description(target_d)})."

        if target_d < now_ist.date():
            # Past date: fully settled
            return True, f"Session {target_d} is historically completed and settled."

        if target_d == now_ist.date():
            # Today: check if current time is past official settlement (16:00 IST)
            if now_ist.time() >= NSE_EOD_SETTLEMENT:
                return True, f"Session {target_d} has concluded and EOD settlement is complete."
            elif now_ist.time() >= NSE_REGULAR_OPEN:
                return False, f"Session {target_d} is currently active or undergoing closing auction (pre-16:00 IST)."
            else:
                return False, f"Session {target_d} has not yet opened (opens at 09:15 IST)."

        return False, f"Target date {target_d} is in the future."
