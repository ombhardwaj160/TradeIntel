"""
Forward Paper-Trading Operations Package (Phase 12I).
"""

from src.operations.calendar import NSEMarketCalendar, NSE_TRADING_HOLIDAYS, NSE_MUHURAT_SESSIONS
from src.operations.data_validator import ForwardDataIngestionValidator
from src.operations.workflow import DailyForwardOperationsWorkflow
from src.operations.automation import ScheduledEODRunner

__all__ = [
    "NSEMarketCalendar",
    "NSE_TRADING_HOLIDAYS",
    "NSE_MUHURAT_SESSIONS",
    "ForwardDataIngestionValidator",
    "DailyForwardOperationsWorkflow",
    "ScheduledEODRunner",
]
