"""
Global Stock Explorer Page for AI Trading Intelligence.
Implements Groww-style instant multi-criteria search, instrument catalog filtering,
on-demand genuine historical ingestion, Parquet caching, and transparent status reporting.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typing import List, Dict, Any, Optional
import streamlit as st
import pandas as pd
from datetime import datetime

from src.data.schemas import Exchange, AssetClass
from src.data.discovery import GlobalStockDiscoveryEngine, SearchResultItem
from src.data.on_demand import OnDemandDataService
from src.paper_trading.watchlist import WatchlistManager
from src.dashboard.components import render_system_posture_banner


def render_explore_page(
    discovery_engine: GlobalStockDiscoveryEngine,
    on_demand_svc: OnDemandDataService,
    watchlist_mgr: WatchlistManager,
    stock_page=None,
):
    """Renders the Groww-inspired Global Stock Explorer & Ingestion Workspace."""
    st.markdown("### 🔍 Global Stock Explorer")
    st.caption("Discover, inspect, and ingest any listed NSE/BSE security on-demand with local Parquet caching.")

    # 1. Search Bar & Filter Controls
    search_col, filter_col1, filter_col2 = st.columns([2.5, 1, 1])
    
    with search_col:
        query = st.text_input(
            "Search Indian Equities, ETFs & Indices",
            value=st.session_state.get("explore_query", ""),
            placeholder="Search by company name, NSE symbol, BSE symbol (e.g. Reliance, HAL, DMART, NIFTY)...",
            key="explore_search_input",
        )

    with filter_col1:
        exchange_filter = st.selectbox(
            "Exchange",
            options=["ALL", "NSE", "BSE"],
            index=0,
            key="explore_exchange_filter",
        )

    with filter_col2:
        class_filter = st.selectbox(
            "Asset Class",
            options=["ALL", "EQUITY", "ETF", "INDEX"],
            index=0,
            key="explore_class_filter",
        )

    exch_val = None if exchange_filter == "ALL" else exchange_filter
    class_val = None if class_filter == "ALL" else class_filter

    # 2. Coverage Notice & Inventory Stats
    inv = discovery_engine.get_cached_inventory()
    st.markdown(
        f"""
        <div style="display: flex; gap: 12px; margin-bottom: 16px; font-size: 0.85rem; color: #64748b;">
            <span>📁 <strong>Locally Cached</strong>: {len(inv)} instruments</span> • 
            <span>📋 <strong>Master Catalog</strong>: 111+ indexed securities</span> • 
            <span>🌐 <strong>Online Resolution</strong>: Yahoo Finance (On-demand)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Search Results Execution
    results: List[SearchResultItem] = []
    if query.strip():
        with st.spinner(f"Searching catalog & resolving '{query}'..."):
            results = discovery_engine.search(
                query=query.strip(),
                exchange_filter=exch_val,
                asset_class_filter=class_val,
                limit=15,
            )
    else:
        # Show prominent catalog sample if search is blank
        results = discovery_engine.search(
            query="",
            exchange_filter=exch_val,
            asset_class_filter=class_val,
            limit=12,
        )

    # 4. Results Display
    if not results and query.strip():
        st.warning(f"No listed Indian securities matched '{query}'. Try searching by symbol (e.g., 'HAL', 'DMART') or company name.")
        st.info("Note: The platform connects to genuine market providers. Fabricated or non-existent symbols are rejected without silent substitution.")
    elif results:
        st.write(f"Showing **{len(results)}** matching instruments:")
        
        # Current watchlist symbols for quick toggle detection
        current_wl = {item.symbol: item for item in watchlist_mgr.get_watchlist()}

        for idx, item in enumerate(results):
            sym = item.symbol
            exch = item.exchange
            is_in_wl = sym in current_wl
            
            with st.container():
                col_info, col_cache, col_actions = st.columns([2.5, 1.8, 1.8])
                
                with col_info:
                    st.markdown(f"**{item.name}**")
                    fno_badge = '<span class="tag-pill" style="color: #3b82f6;">F&O</span>' if item.is_fno else ""
                    st.markdown(
                        f"""
                        <div style="display: flex; gap: 8px; align-items: center; margin-top: -6px;">
                            <span class="stock-symbol">{sym}</span>
                            <span class="tag-pill">{exch}</span>
                            <span class="tag-pill">{item.asset_class}</span>
                            {fno_badge}
                        </div>
                        <div style="font-size: 0.75rem; color: #64748b; margin-top: 2px;">
                            Sector: {item.sector} | Industry: {item.industry}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with col_cache:
                    if item.is_cached:
                        st.markdown(
                            f"""
                            <div style="padding-top: 6px;">
                                <span class="tag-cached">✓ CACHED</span>
                                <div style="font-size: 0.75rem; color: #334155; margin-top: 4px;">
                                    <strong>{item.bars_count:,}</strong> daily candles<br>
                                    Latest: <code>{item.latest_date or 'N/A'}</code>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            """
                            <div style="padding-top: 6px;">
                                <span class="tag-pill">NOT CACHED</span>
                                <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">
                                    Available for on-demand fetch
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with col_actions:
                    btn_col1, btn_col2 = st.columns(2)
                    
                    with btn_col1:
                        # Open Stock Details
                        if st.button("Details", key=f"exp_details_{sym}_{exch}_{idx}", use_container_width=True):
                            st.session_state["selected_symbol"] = sym
                            st.session_state["selected_exchange"] = exch
                            if stock_page is not None:
                                st.switch_page(stock_page)

                    with btn_col2:
                        # On-demand Fetch or Refresh
                        action_label = "Refresh" if item.is_cached else "Fetch"
                        if st.button(action_label, key=f"exp_fetch_{sym}_{exch}_{idx}", use_container_width=True):
                            with st.spinner(f"Ingesting {sym} ({exch})..."):
                                exch_enum = Exchange.NSE if exch == "NSE" else Exchange.BSE
                                res = on_demand_svc.get_or_fetch(
                                    symbol=sym,
                                    exchange=exch_enum,
                                    force_refresh=True,
                                    sector=item.sector,
                                    industry=item.industry,
                                    name=item.name,
                                )
                                if res["status"] in ("FETCH_SUCCESS", "CACHED_AVAILABLE"):
                                    st.success(f"✓ Ingested {res['bars_count']:,} candles for {sym} ({res['earliest_date']} to {res['latest_date']})")
                                    st.rerun()
                                else:
                                    st.error(f"Failed: {res.get('message', 'Data unavailable')}")

                    # Watchlist toggle button
                    wl_btn_label = "★ In Watchlist" if is_in_wl else "☆ Add Watchlist"
                    if st.button(wl_btn_label, key=f"exp_wl_{sym}_{exch}_{idx}", use_container_width=True):
                        exch_enum = Exchange.NSE if exch == "NSE" else Exchange.BSE
                        if is_in_wl:
                            watchlist_mgr.remove_symbol(sym, exch_enum)
                            st.toast(f"Removed {sym} from watchlist")
                        else:
                            watchlist_mgr.add_symbol(sym, exch_enum, description=item.name)
                            st.toast(f"Added {sym} to watchlist")
                        st.rerun()

                st.markdown("<hr style='margin: 8px 0; border: none; border-bottom: 1px solid #f1f5f9;'>", unsafe_allow_html=True)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
    from src.data.instrument_registry import InstrumentRegistry
    from src.data.storage import ParquetCandleStore
    from src.data.manifest import ManifestManager
    from src.data.discovery import GlobalStockDiscoveryEngine
    from src.data.on_demand import OnDemandDataService
    from src.paper_trading.watchlist import WatchlistManager
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Explore", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    reg = InstrumentRegistry(DATABASE_PATH)
    cs = ParquetCandleStore(PROCESSED_DATA_DIR)
    mm = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    discovery = GlobalStockDiscoveryEngine(registry=reg, candle_store=cs)
    on_demand = OnDemandDataService(registry=reg, candle_store=cs, manifest_mgr=mm)
    wl = WatchlistManager()
    render_explore_page(discovery_engine=discovery, on_demand_svc=on_demand, watchlist_mgr=wl)

