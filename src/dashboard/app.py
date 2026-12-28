"""The local trading workspace."""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
from src.dashboard.styles import get_custom_css, get_workspace_css
from src.dashboard.market_workspace import RecentStocks, render_market_home
from src.dashboard.pages.stock_search import render_stock_search
from src.dashboard.pages.scanner import render_scanner
from src.dashboard.pages.heatmap import render_heatmap
from src.dashboard.pages.equity_forecast import render_equity_forecast
from src.dashboard.pages.home import render_home_page
from src.dashboard.pages.explore import render_explore_page
from src.dashboard.pages.opportunities import render_opportunities_page
from src.dashboard.pages.watchlist import render_watchlist_page
from src.dashboard.pages.fno import render_fno_page
from src.dashboard.pages.portfolio import render_portfolio_page
from src.dashboard.pages.analytics import render_analytics_page
from src.dashboard.pages.forward_paper_trading import render_forward_paper_trading_page
from src.dashboard.pages.trading_monitor import render_trading_monitor_page
from src.dashboard.pages.settings import render_settings_page
from src.dashboard.pages.quant_lab import render_quant_lab
from src.dashboard.pages.intelligence import render_intelligence

@st.cache_resource
def get_dashboard_services():
    registry = InstrumentRegistry(DATABASE_PATH)
    store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifests = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    discovery = GlobalStockDiscoveryEngine(registry, store)
    on_demand = OnDemandDataService(registry, store, manifests)
    return registry, store, manifests, discovery, on_demand, WatchlistManager(), PaperJournal(DATABASE_PATH), RecentStocks()



def main():
    st.set_page_config(page_title="TradeIntel", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")
    registry, store, manifests, discovery, on_demand, watchlist, journal, recent = get_dashboard_services()
    st.session_state.setdefault("theme", "light")
    st.session_state.setdefault("selected_symbol", "RELIANCE")
    st.session_state.setdefault("selected_exchange", "NSE")
    theme = st.query_params.get("theme", st.session_state.theme)
    if theme in ("light", "dark"):
        st.session_state.theme = theme
    st.markdown(get_custom_css(st.session_state.theme) + get_workspace_css(st.session_state.theme), unsafe_allow_html=True)


    def home():
        render_market_home(discovery, store, manifests, watchlist, recent, detail_page, on_demand)


    def scanner():
        render_scanner(discovery, store, manifests, paper_page, "Stocks", detail_page)


    def detail():
        render_equity_forecast(discovery, store, manifests, on_demand, watchlist, recent, paper_page)


    def heatmap():
        render_heatmap(discovery, store, manifests, watchlist, detail_page, on_demand)


    def watch():
        render_watchlist_page(store, watchlist, detail_page, manifests)


    def derivatives():
        render_fno_page(registry, paper_page)


    def paper():
        render_portfolio_page(journal, store, registry)


    def quant():
        render_quant_lab(discovery, store, manifests, registry, paper_page, detail_page)


    def intelligence():
        render_intelligence(discovery,registry,journal,paper_page,detail_page)


    def market_overview():
        render_home_page(store, watchlist, discovery, detail_page)


    def explore():
        render_explore_page(discovery, on_demand, watchlist, detail_page)


    def opportunities():
        inventory = discovery.get_cached_inventory()
        candidates = [row for row in discovery.list_nse_equities() if f"NSE:{row['symbol']}" in inventory]
        render_opportunities_page(store, watchlist, journal, candidates, paper_page, detail_page)


    def analytics():
        render_analytics_page(store)


    def legacy_stock_detail():
        symbol = st.session_state.selected_symbol
        exchange = st.session_state.selected_exchange
        if not st.session_state.get("stock_handoff"):
            st.session_state.stock_handoff = (exchange, symbol, symbol)
        detail()


    detail_page = st.Page(detail, title="Stock detail", url_path="ai_analysis")
    paper_page = st.Page(paper, title="Paper Trading", url_path="portfolio")
    primary_pages = [
        st.Page(home, title="Home", url_path="dashboard", default=True),
        st.Page(scanner, title="Stocks", url_path="stocks"),
        st.Page(heatmap, title="Heatmap", url_path="heatmap"),
        st.Page(intelligence, title="Intelligence", url_path="intelligence"),
        st.Page(watch, title="Watchlist", url_path="watchlist"),
        st.Page(derivatives, title="F&O", url_path="fno"),
        paper_page,
    ]
    research_pages = [
        detail_page,
        st.Page(quant, title="Quant Lab", url_path="quant"),
        st.Page(market_overview, title="Market overview", url_path="home"),
        st.Page(explore, title="Data explorer", url_path="explore"),
        st.Page(opportunities, title="Research scores", url_path="opportunities"),
        st.Page(legacy_stock_detail, title="Stock analysis", url_path="stock_analysis"),
        st.Page(render_forward_paper_trading_page, title="Forward testing", url_path="forward_paper_trading"),
        st.Page(render_trading_monitor_page, title="Trading monitor", url_path="trading_monitor"),
        st.Page(analytics, title="Analytics", url_path="analytics"),
        st.Page(render_settings_page, title="Settings", url_path="settings"),
    ]
    pg = st.navigation({"Workspace": primary_pages, "More": research_pages}, position="hidden")
    brand, mode = st.columns([3, 1])
    brand.markdown('<div class="workspace-brand">TradeIntel<span>Stocks made clear</span></div>', unsafe_allow_html=True)
    mode.caption("Market data · Paper mode")
    with st.container(horizontal=True):
        for page in primary_pages:
            st.page_link(page)
        with st.popover("More"):
            for page in research_pages:
                st.page_link(page)
    st.divider()
    stock = render_stock_search(discovery, "global_stock_search")
    if stock:
        st.session_state.stock_handoff = stock
        st.session_state.selected_exchange, st.session_state.selected_symbol = stock[:2]
        st.switch_page(detail_page)
    pg.run()


if __name__ == "__main__":
    main()
