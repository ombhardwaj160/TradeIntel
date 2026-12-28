"""
Five-Day Opportunities Intelligence Dashboard Page.
Displays ranked short-term equity candidates, factor score decompositions,
entry/stop/target boundaries, net return estimates, and paper-trading integration.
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
import numpy as np
import plotly.graph_objects as go

from src.data.storage import ParquetCandleStore
from src.analysis.market_regime import MarketRegimeResult, MarketRegime
from src.analysis.opportunity_ranker import FiveDayOpportunityRanker, OpportunityStatus, OpportunityScorecard
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.journal import PaperJournal
from src.dashboard.components import render_metric_card, render_stock_chart, render_cost_breakdown_table


@st.cache_data(show_spinner=False, max_entries=4)
def ranked_catalog(catalog, signature, _store):
    return FiveDayOpportunityRanker(candle_store=_store).rank_universe(catalog)


def render_opportunities_page(
    candle_store: ParquetCandleStore,
    watchlist_mgr: WatchlistManager,
    journal: PaperJournal,
    candidate_catalog: List[Dict[str, str]],
    paper_page=None,
    stock_page=None,
):
    """Renders the Five-Day Opportunity Intelligence Engine Workspace."""
    st.markdown("### 🎯 Five-Day Opportunity Intelligence Engine")
    st.caption("Historical research scores. Heuristic returns and probabilities have no measured predictive accuracy. Open a stock for its tested outlook.")

    # 1. Initialize Ranker
    from src.dashboard.market_workspace import price_inventory_signature
    signature = price_inventory_signature(candle_store)

    query=st.text_input('Choose stocks before scoring',placeholder='Symbol or company name',key='legacy_score_query').strip().upper()
    catalog=[r for r in candidate_catalog if not query or query in r.get('symbol','').upper() or query in r.get('name','').upper()]
    size=st.selectbox('Stocks per research batch',[10,25,50,100],index=1,key='legacy_score_size');pages=max(1,(len(catalog)+size-1)//size)
    batch=int(st.number_input('Research batch',1,pages,key=f'legacy_score_batch_{query}_{size}'));candidate_catalog=catalog[(batch-1)*size:batch*size]
    st.caption(f'{len(catalog):,} matching cached stocks · Batch {batch} of {pages}. These heuristic scores are separate from validated prediction research in Intelligence.')
    selection=(query,size,batch,repr(signature))
    if st.button('Run this research batch',key='legacy_run_scores'):st.session_state.legacy_score_request=selection
    if st.session_state.get('legacy_score_request')!=selection:
        st.info('Choose a batch and run it to calculate historical scores. All cached stocks remain searchable across batches.');return
    if not candidate_catalog:st.info('No matching cached stocks.');return

    # 2. Evaluate Universe
    with st.spinner("Analyzing macro regime and scoring equities..."):
        scorecards, macro_regime, is_no_trade = ranked_catalog(candidate_catalog, signature, candle_store)

    # 3. Macro Regime Summary Banner
    r_color = "#00b386" if "BULLISH" in macro_regime.regime.value else ("#eb5b3c" if "BEARISH" in macro_regime.regime.value else "#d97706")
    st.markdown(
        f"""
        <div class="groww-card" style="border-left: 4px solid {r_color} !important; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-size: 0.82rem; font-weight: 700; color: #64748b;">MACRO MARKET REGIME</span>
                <span class="tag-pill" style="color: {r_color}; font-weight: 700; font-size: 0.85rem;">{macro_regime.regime.value}</span>
            </div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #0f172a; margin-bottom: 4px;">
                {macro_regime.rationale}
            </div>
            <div style="font-size: 0.8rem; color: #64748b;">
                NIFTY 50: <strong>₹{macro_regime.nifty_price:,.2f}</strong> ({macro_regime.nifty_20d_ret:+.1f}% 20D) • 
                INDIA VIX: <strong>{macro_regime.vix_level:.2f}</strong> • 
                Regime score: <strong>{macro_regime.confidence * 100:.0f}%</strong> • 
                As of Date: <code>{macro_regime.as_of_date} (EOD)</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_no_trade:
        st.markdown(
            """
            <div class="verdict-banner">
                <strong>🛑 SYSTEM STATUS: NO TRADE ADVISORY</strong><br>
                Macro uncertainty, elevated volatility, or sub-threshold risk/reward across the universe indicates 
                <strong>zero high-conviction opportunities</strong>. Capital preservation is enforced.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Summary Metrics
    strong_count = sum(1 for c in scorecards if c.status == OpportunityStatus.STRONG_CANDIDATE)
    watch_count = sum(1 for c in scorecards if c.status == OpportunityStatus.WATCH)
    avg_rr = np.mean([c.trade_setup.risk_reward_ratio for c in scorecards]) if scorecards else 0.0

    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        render_metric_card("Evaluated Equities", len(scorecards), subtext="Genuine historical Parquet")
    with mc2:
        render_metric_card("Strong Candidates", strong_count, subtext="Meets all conviction gates")
    with mc3:
        render_metric_card("Watchlist Setups", watch_count, subtext="Monitoring for breakout")
    with mc4:
        render_metric_card("Average Risk/Reward", f"{avg_rr:.2f}R", subtext="Round-trip trade setups")

    st.markdown("---")

    # 5. Interactive Sorting & Filter Controls
    f_c1, f_c2, f_c3, f_c4 = st.columns([1.5, 1.2, 1.2, 1.5])
    
    with f_c1:
        search_query = st.text_input("Search Candidate", placeholder="Filter by symbol or company...", key="opp_search_kw")
    with f_c2:
        status_filter = st.selectbox("Status Filter", ["ALL", "STRONG_CANDIDATE", "WATCH", "WEAK", "AVOID"], key="opp_status_flt")
    with f_c3:
        sort_by = st.selectbox("Sort Candidates By", ["Composite Score", "Expected Return", "Risk/Reward", "Probability Up"], key="opp_sort_by")
    with f_c4:
        sector_filter = st.selectbox(
            "Sector Filter",
            options=["ALL"] + sorted(list(set(c.sector for c in scorecards))),
            key="opp_sector_flt",
        )

    # Apply Filters
    filtered_cards = scorecards
    if search_query.strip():
        q_up = search_query.strip().upper()
        filtered_cards = [c for c in filtered_cards if q_up in c.symbol or q_up in c.company_name.upper()]
    if status_filter != "ALL":
        filtered_cards = [c for c in filtered_cards if c.status.value == status_filter]
    if sector_filter != "ALL":
        filtered_cards = [c for c in filtered_cards if c.sector == sector_filter]

    # Apply Sorting
    if sort_by == "Expected Return":
        filtered_cards.sort(key=lambda x: x.forecast.expected_return_5d_pct, reverse=True)
    elif sort_by == "Risk/Reward":
        filtered_cards.sort(key=lambda x: x.trade_setup.risk_reward_ratio, reverse=True)
    elif sort_by == "Probability Up":
        filtered_cards.sort(key=lambda x: x.forecast.probability_up, reverse=True)
    else:
        filtered_cards.sort(key=lambda x: x.composite_score, reverse=True)

    # 6. Opportunities Ranked Table
    st.markdown(f"#### Ranked Opportunities ({len(filtered_cards)} displayed)")

    if not filtered_cards:
        st.info("No opportunity candidates matched the current filter criteria.")
    else:
        # Table Overview
        table_rows = []
        for c in filtered_cards:
            risk_level = "High" if c.factor_scores.raw_metrics.get("atr_pct", 2.0) > 3.0 else ("Low" if c.factor_scores.raw_metrics.get("atr_pct", 2.0) < 1.8 else "Medium")
            table_rows.append({
                "Rank": c.rank,
                "Symbol": c.symbol,
                "Company": c.company_name[:24],
                "Sector": c.sector[:18],
                "LTP": f"₹{c.trade_setup.current_price:,.2f}",
                "Score": f"{c.composite_score:.1f}",
                "Heuristic 5D return": f"{c.forecast.expected_return_5d_pct:+.2f}%",
                "Heuristic up probability": f"{c.forecast.probability_up * 100:.0f}%",
                "Risk": risk_level,
                "R:R": f"{c.trade_setup.risk_reward_ratio:.2f}R",
                "Net Return": f"{c.trade_setup.net_return_tgt1_pct:+.2f}%",
                "Status": c.status.value,
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown("---")

        # 7. Candidate Detail Inspection & Paper-Trading Dispatch
        st.markdown("#### 🔬 Detailed Candidate Inspection")
        st.caption("Inspect individual factor scores, trade setup boundaries, and dispatch directly to paper trading.")

        top_candidates = [f"{c.symbol} ({c.company_name})" for c in filtered_cards]
        selected_cand_str = st.selectbox("Select Candidate to Inspect:", options=top_candidates, index=0, key="opp_inspect_sel")
        selected_symbol = selected_cand_str.split(" ")[0]
        card = next((c for c in filtered_cards if c.symbol == selected_symbol), filtered_cards[0])

        with st.container():
            col_chart, col_details = st.columns([1.7, 1.3])

            with col_chart:
                st.markdown(f"##### {card.symbol} — Technical Setup & Boundaries")
                df_stock = candle_store.load_candles(f"{card.exchange}:{card.symbol}", "1d", card.exchange)
                if df_stock is not None and not df_stock.empty:
                    curr_theme = st.session_state.get("theme", "light")
                    fig = render_stock_chart(df_stock, symbol=card.symbol, timeframe="3M", show_ma=True, theme=curr_theme)
                    # Add horizontal lines for Entry, SL, and Target
                    fig.add_hline(y=card.trade_setup.current_price, line_dash="dash", line_color="#3b82f6", annotation_text="Entry")
                    fig.add_hline(y=card.trade_setup.stop_loss, line_dash="dot", line_color="#ef4444", annotation_text="Stop-Loss")
                    fig.add_hline(y=card.trade_setup.target_1, line_dash="dot", line_color="#10b981", annotation_text="Target 1")
                    st.plotly_chart(fig, use_container_width=True)

            with col_details:
                st.markdown(f"##### Candidate Scorecard: **{card.composite_score} / 100**")
                status_color = "#00b386" if card.status == OpportunityStatus.STRONG_CANDIDATE else ("#f59e0b" if card.status == OpportunityStatus.WATCH else "#eb5b3c")
                st.markdown(
                    f"""
                    <div style="background-color: #f8fafc; border-radius: 8px; padding: 12px; margin-bottom: 12px;">
                        <span style="font-size: 0.8rem; color: #64748b;">OPPORTUNITY STATUS</span><br>
                        <span style="font-weight: 700; color: {status_color}; font-size: 1.1rem;">{card.status.value}</span>
                        <div style="font-size: 0.78rem; color: #64748b; margin-top: 4px;">
                            Entry Zone: <strong>{card.trade_setup.entry_low:,.2f} – ₹{card.trade_setup.entry_high:,.2f}</strong><br>
                            Stop-Loss: <strong>₹{card.trade_setup.stop_loss:,.2f}</strong> | Target: <strong>₹{card.trade_setup.target_1:,.2f}</strong> ({card.trade_setup.risk_reward_ratio:.2f}R)<br>
                            Est. Costs: <strong>₹{card.trade_setup.estimated_costs_inr:.2f}</strong> | Net Return: <strong>{card.trade_setup.net_return_tgt1_pct:+.2f}%</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Factor Decomposition Progress Bars
                st.markdown("###### Factor Score Breakdown (0-100):")
                f = card.factor_scores
                factor_display = [
                    ("Relative Strength (20%)", f.relative_strength),
                    ("Momentum (15%)", f.momentum),
                    ("Trend Quality (15%)", f.trend_quality),
                    ("Sector Strength (10%)", f.sector_strength),
                    ("Volume Confirmation (10%)", f.volume_confirmation),
                    ("Price Structure (10%)", f.price_structure),
                    ("Regime Compatibility (10%)", f.regime_compatibility),
                    ("Risk/Reward (5%)", f.risk_reward),
                    ("Data Quality (5%)", f.data_quality),
                ]
                for label, val in factor_display:
                    st.caption(f"{label}: **{val:.0f}/100**")
                    st.progress(val / 100.0)

            # Action Buttons Row
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                if st.button(f"Open {card.symbol} in Stocks", key=f"opp_open_stock_{card.symbol}", disabled=stock_page is None, use_container_width=True):
                    st.session_state["selected_symbol"] = card.symbol
                    st.session_state["selected_exchange"] = card.exchange
                    st.switch_page(stock_page)

            with btn_col2:
                wl_items = {item.symbol: item for item in watchlist_mgr.get_watchlist()}
                is_in_wl = card.symbol in wl_items
                wl_label = "★ In Watchlist" if is_in_wl else "☆ Add to Watchlist"
                if st.button(wl_label, key=f"opp_add_wl_{card.symbol}", use_container_width=True):
                    if is_in_wl:
                        watchlist_mgr.remove_symbol(card.symbol)
                        st.toast(f"Removed {card.symbol} from watchlist")
                    else:
                        watchlist_mgr.add_symbol(card.symbol, description=card.company_name)
                        st.toast(f"Added {card.symbol} to watchlist")
                    st.rerun()

            with btn_col3:
                if paper_page and st.button("Open Paper Trading", key=f"opp_send_pt_{card.symbol}"):
                    st.switch_page(paper_page)

    st.markdown("---")
    st.info("⚠️ Research Disclosure: Five-day opportunity scores and return estimates are causal statistical indicators for research and paper-trading simulation. They do not constitute guaranteed returns, financial recommendations, or broker execution signals.")


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR
    from src.data.instrument_registry import InstrumentRegistry
    from src.data.storage import ParquetCandleStore
    from src.data.discovery import GlobalStockDiscoveryEngine
    from src.paper_trading.watchlist import WatchlistManager
    from src.paper_trading.journal import PaperJournal
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Opportunities", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    reg = InstrumentRegistry(DATABASE_PATH)
    cs = ParquetCandleStore(PROCESSED_DATA_DIR)
    discovery = GlobalStockDiscoveryEngine(registry=reg, candle_store=cs)
    wl = WatchlistManager()
    jrnl = PaperJournal(DATABASE_PATH)
    candidates = discovery.list_nse_equities()
    render_opportunities_page(candle_store=cs, watchlist_mgr=wl, journal=jrnl, candidate_catalog=candidates)

