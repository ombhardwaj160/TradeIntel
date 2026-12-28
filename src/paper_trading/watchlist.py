"""Configurable watchlist management for liquid Indian equities."""

import json
from pathlib import Path
from typing import List, Dict, Any
from pydantic import BaseModel, Field

from config.settings import DATA_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe

WATCHLIST_FILE = DATA_DIR / "paper_watchlist.json"

DEFAULT_NSE_WATCHLIST = [
    {"symbol": "RELIANCE", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Reliance Industries Ltd"},
    {"symbol": "TCS", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Tata Consultancy Services Ltd"},
    {"symbol": "INFY", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Infosys Ltd"},
    {"symbol": "HDFCBANK", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "HDFC Bank Ltd"},
    {"symbol": "ICICIBANK", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "ICICI Bank Ltd"},
    {"symbol": "LT", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Larsen & Toubro Ltd"},
    {"symbol": "SBIN", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "State Bank of India"},
    {"symbol": "BHARTIARTL", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Bharti Airtel Ltd"},
    {"symbol": "ITC", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "ITC Ltd"},
    {"symbol": "KOTAKBANK", "exchange": "NSE", "asset_class": "EQUITY", "timeframe": "1d", "description": "Kotak Mahindra Bank Ltd"},
]


class WatchlistItem(BaseModel):
    symbol: str
    exchange: Exchange = Exchange.NSE
    asset_class: AssetClass = AssetClass.EQUITY
    timeframe: Timeframe = Timeframe.D1
    description: str = ""


class WatchlistManager:
    """Manages the active paper-trading watchlist persistently."""

    def __init__(self, file_path: Path = WATCHLIST_FILE):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._save_raw(DEFAULT_NSE_WATCHLIST)

    def _save_raw(self, items: List[Dict[str, Any]]) -> None:
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)

    def get_watchlist(self) -> List[WatchlistItem]:
        """Load configured watchlist items."""
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [
                WatchlistItem(
                    symbol=item["symbol"],
                    exchange=Exchange(item.get("exchange", "NSE")),
                    asset_class=AssetClass(item.get("asset_class", "EQUITY")),
                    timeframe=Timeframe(item.get("timeframe", "1d")),
                    description=item.get("description", ""),
                )
                for item in data
            ]
        except Exception:
            return [WatchlistItem(**item) for item in DEFAULT_NSE_WATCHLIST]

    def add_symbol(self, symbol: str, exchange: Exchange = Exchange.NSE, description: str = "") -> None:
        """Add a new symbol to the watchlist."""
        current = self.get_watchlist()
        clean_sym = symbol.strip().upper()
        if not any(item.symbol == clean_sym and item.exchange == exchange for item in current):
            current.append(
                WatchlistItem(
                    symbol=clean_sym,
                    exchange=exchange,
                    asset_class=AssetClass.EQUITY,
                    timeframe=Timeframe.D1,
                    description=description,
                )
            )
            raw = [
                {
                    "symbol": i.symbol,
                    "exchange": i.exchange.value,
                    "asset_class": i.asset_class.value,
                    "timeframe": i.timeframe.value,
                    "description": i.description,
                }
                for i in current
            ]
            self._save_raw(raw)

    def remove_symbol(self, symbol: str, exchange: Exchange = Exchange.NSE) -> None:
        """Remove a symbol from the watchlist."""
        current = self.get_watchlist()
        clean_sym = symbol.strip().upper()
        filtered = [i for i in current if not (i.symbol == clean_sym and i.exchange == exchange)]
        raw = [
            {
                "symbol": i.symbol,
                "exchange": i.exchange.value,
                "asset_class": i.asset_class.value,
                "timeframe": i.timeframe.value,
                "description": i.description,
            }
            for i in filtered
        ]
        self._save_raw(raw)
