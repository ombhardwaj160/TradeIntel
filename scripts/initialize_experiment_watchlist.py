"""
Initialize and verify paper trading experiment watchlist.
"""
import sys
import os
from pathlib import Path

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paper_trading.watchlist import WatchlistManager, WatchlistItem
from src.data.schemas import Exchange, AssetClass, Timeframe

def main():
    wm = WatchlistManager()
    items = [
        WatchlistItem(
            symbol="RELIANCE",
            exchange=Exchange.NSE,
            asset_class=AssetClass.EQUITY,
            timeframe=Timeframe.D1,
            description="Reliance Industries Ltd - Large Cap Energy & Conglomerate"
        ),
        WatchlistItem(
            symbol="TCS",
            exchange=Exchange.NSE,
            asset_class=AssetClass.EQUITY,
            timeframe=Timeframe.D1,
            description="Tata Consultancy Services Ltd - Large Cap IT"
        ),
        WatchlistItem(
            symbol="INFY",
            exchange=Exchange.NSE,
            asset_class=AssetClass.EQUITY,
            timeframe=Timeframe.D1,
            description="Infosys Ltd - Large Cap IT"
        ),
    ]
    wm._save_raw([item.model_dump() for item in items])
    loaded = wm.get_watchlist()
    print(f"Successfully configured active experiment watchlist with {len(loaded)} instruments:")
    for item in loaded:
        print(f"  - {item.exchange.value}:{item.symbol} ({item.timeframe.value}) - {item.description}")

if __name__ == "__main__":
    main()
