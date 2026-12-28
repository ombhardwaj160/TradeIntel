import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.discovery import GlobalStockDiscoveryEngine
from src.data.on_demand import OnDemandDataService
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.journal import PaperJournal
from src.analysis.relative_strength import RelativeStrengthAnalyzer

from src.dashboard.pages.home import render_home_page
from src.dashboard.pages.explore import render_explore_page
from src.dashboard.pages.opportunities import render_opportunities_page
from src.dashboard.pages.watchlist import render_watchlist_page
from src.dashboard.pages.stocks import render_stocks_page
from src.dashboard.pages.fno import render_fno_page
from src.dashboard.pages.portfolio import render_portfolio_page
from src.dashboard.pages.ai_analysis import render_ai_analysis_page
from src.dashboard.pages.analytics import render_analytics_page
from src.dashboard.pages.forward_paper_trading import render_forward_paper_trading_page
from src.dashboard.pages.trading_monitor import render_trading_monitor_page
from src.dashboard.pages.settings import render_settings_page

print("=== INITIALIZING SHARED BACKEND SERVICES ===")
reg = InstrumentRegistry(DATABASE_PATH)
cs = ParquetCandleStore(PROCESSED_DATA_DIR)
mm = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
discovery = GlobalStockDiscoveryEngine(registry=reg, candle_store=cs)
on_demand = OnDemandDataService(registry=reg, candle_store=cs, manifest_mgr=mm)
watchlist = WatchlistManager()
journal = PaperJournal(DATABASE_PATH)
rs_analyzer = RelativeStrengthAnalyzer(candle_store=cs, registry=reg)
print("Backend services initialized successfully.")

raw_catalog = discovery.search(query="", limit=50)
candidates = [
    {"symbol": item.symbol, "name": item.name, "sector": item.sector, "exchange": item.exchange}
    for item in raw_catalog
    if item.asset_class == "EQUITY"
]

page_tests = [
    ("Home", lambda: render_home_page(candle_store=cs, watchlist_mgr=watchlist, discovery_engine=discovery)),
    ("Explore", lambda: render_explore_page(discovery_engine=discovery, on_demand_svc=on_demand, watchlist_mgr=watchlist)),
    ("Opportunities", lambda: render_opportunities_page(candle_store=cs, watchlist_mgr=watchlist, journal=journal, candidate_catalog=candidates[:2])),
    ("Forward Paper Trading", lambda: render_forward_paper_trading_page()),
    ("Trading Monitor", lambda: render_trading_monitor_page()),
    ("Watchlist", lambda: render_watchlist_page(candle_store=cs, watchlist_mgr=watchlist)),
    ("Stocks", lambda: render_stocks_page(candle_store=cs, registry=reg, watchlist_mgr=watchlist, rs_analyzer=rs_analyzer)),
    ("F&O", lambda: render_fno_page(registry=reg)),
    ("Portfolio", lambda: render_portfolio_page(journal=journal, candle_store=cs)),
    ("AI Analysis", lambda: render_ai_analysis_page()),
    ("Analytics", lambda: render_analytics_page(candle_store=cs)),
    ("Settings", lambda: render_settings_page()),
]

print("\n=== EXECUTING RENDER FUNCTION DIAGNOSTIC PASS ===")
results = {}
for name, fn in page_tests:
    try:
        print(f"Testing [{name}] execution...")
        fn()
        results[name] = "SUCCESS (No unhandled exceptions)"
        print(f"  -> [{name}] completed successfully.")
    except Exception as e:
        results[name] = f"FAILED with exception: {type(e).__name__}: {e}"
        print(f"  -> [{name}] FAILED: {type(e).__name__}: {e}")

print("\n=== DIAGNOSTIC SUMMARY ===")
for name, status in results.items():
    print(f"{name:25}: {status}")
