"""
Application Configuration and Constants.
Ensures local-first privacy, sensible risk boundaries, and market hours.
"""

from pathlib import Path
import os
from typing import Dict, Any

# Root Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = Path(os.environ.get("TRADEINTEL_MARKET_DATA", str(DATA_DIR / "processed")))
MANIFESTS_DIR = DATA_DIR / "manifests"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = BASE_DIR / "models" / "saved"
DATABASE_PATH = BASE_DIR / "trading_journal.sqlite3"

# Data Engine
DATA_SCHEMA_VERSION = "2.0"

# Market & Timezone Configuration
DEFAULT_TIMEZONE = "Asia/Kolkata"
STORAGE_TIMEZONE = "UTC"
NSE_REGULAR_OPEN = "09:15"
NSE_REGULAR_CLOSE = "15:30"
NSE_TRADING_DAYS = [0, 1, 2, 3, 4]  # Monday to Friday

# Default Risk Parameters
DEFAULT_ACCOUNT_CAPITAL = 100000.0  # ₹1,00,000 INR
DEFAULT_MAX_RISK_PER_TRADE_PCT = 1.0  # 1% per trade
DEFAULT_MAX_PORTFOLIO_RISK_PCT = 5.0  # 5% max risk across all open positions
DEFAULT_SLIPPAGE_PCT = 0.05  # 0.05% slippage estimate
DEFAULT_BROKERAGE_PER_ORDER = 20.0  # ₹20 flat discount broker
DEFAULT_STT_EQUITY_DELIVERY = 0.001  # 0.1% buy & sell
DEFAULT_STT_EQUITY_INTRADAY = 0.00025  # 0.025% sell side only

# UI Settings
DASHBOARD_HOST = "127.0.0.1"
DASHBOARD_PORT = 8501
THEME = "light"

# Supported Timeframes
SUPPORTED_TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1d", "1w"]
