"""
Home Dashboard for AI Trading Intelligence.
Displays Market Overview (Benchmarks), Market Summary (Sectors & Volatility),
AI Market Regime & Risk Summary, and Watchlist Preview.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typing import Dict, Any, List, Optional
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from src.data.schemas import Exchange
from src.data.storage import ParquetCandleStore
from src.dashboard.components import render_benchmark_card, render_edge_not_demonstrated_banner


def get_latest_benchmark_metrics(candle_store: ParquetCandleStore, inst_id: str, exchange: str = "NSE") -> Optional[Dict[str, Any]]:
    """Loads the last two daily bars for a benchmark and calculates change."""
    try:
        df = candle_store.load_candles(inst_id, "1d", exchange)
        if df is None or len(df) < 2:
            return None
        last = df.iloc[-1]
        prev = df.iloc[-2]
        change_abs = float(last["close"] - prev["close"])
        change_pct = float((change_abs / prev["close"]) * 100.0) if prev["close"] != 0 else 0.0
        return {
            "close": float(last["close"]),
            "change_abs": change_abs,
            "change_pct": change_pct,
            "timestamp": str(last["timestamp"]),
            "bars": len(df),
        }
    except Exception:
        return None


def render_home_page(candle_store: ParquetCandleStore, watchlist_mgr, discovery_engine, stock_page=None):
    """Renders the Groww-inspired Home screen."""
    st.markdown("### 📊 Market Overview")
    st.caption("Benchmark indices based on verified genuine historical end-of-day candles.")

    # 1. Core Benchmarks Grid
    col1, col2, col3, col4 = st.columns(4)
    
    benchmarks = [
        ("NIFTY 50", "NSE:NIFTY50", col1),
        ("BANK NIFTY", "NSE:BANKNIFTY", col2),
        ("NIFTY NEXT 50", "NSE:NIFTYNEXT50", col3),
        ("INDIA VIX", "NSE:INDIAVIX", col4),
    ]

    benchmark_data = {}
    for title, inst_id, col in benchmarks:
        metrics = get_latest_benchmark_metrics(candle_store, inst_id)
        benchmark_data[inst_id] = metrics
        with col:
            if metrics:
                render_benchmark_card(
                    title=title,
                    value=metrics["close"],
                    change_abs=metrics["change_abs"],
                    change_pct=metrics["change_pct"],
                    timestamp=metrics["timestamp"],
                    status_label="HISTORICAL (EOD)",
                )
            else:
                st.info(f"{title}: Data currently loading...")

    st.markdown("---")

    # 2. Market Summary & AI Market Summary
    col_summary, col_ai = st.columns([1.1, 1.0])

    with col_summary:
        st.markdown("#### 🏛️ Sector Performance & Market Breadth")
        
        sectors = [
            ("NIFTY IT", "NSE:NIFTYIT"),
            ("NIFTY AUTO", "NSE:NIFTYAUTO"),
            ("NIFTY PHARMA", "NSE:NIFTYPHARMA"),
            ("NIFTY FMCG", "NSE:NIFTYFMCG"),
            ("NIFTY METAL", "NSE:NIFTYMETAL"),
            ("NIFTY REALTY", "NSE:NIFTYREALTY"),
            ("NIFTY ENERGY", "NSE:NIFTYENERGY"),
            ("NIFTY BANK", "NSE:BANKNIFTY"),
        ]

        sector_rows = []
        for s_name, s_id in sectors:
            s_metric = get_latest_benchmark_metrics(candle_store, s_id)
            if s_metric:
                sector_rows.append({
                    "Sector": s_name,
                    "Latest Value": f"₹{s_metric['close']:,.2f}",
                    "1-Day Change %": s_metric["change_pct"],
                    "_change_raw": s_metric["change_pct"],
                })

        if sector_rows:
            sec_df = pd.DataFrame(sector_rows)
            strongest = sec_df.sort_values(by="_change_raw", ascending=False).iloc[0]
            weakest = sec_df.sort_values(by="_change_raw", ascending=True).iloc[0]

            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Strongest Sector</div>
                        <div style="font-weight: 700; font-size: 1.1rem; color: #00b386;">{strongest['Sector']}</div>
                        <span class="badge-pos">+{strongest['1-Day Change %']:.2f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s_col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Weakest Sector</div>
                        <div style="font-weight: 700; font-size: 1.1rem; color: #eb5b3c;">{weakest['Sector']}</div>
                        <span class="badge-neg">{weakest['1-Day Change %']:.2f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            display_df = sec_df[["Sector", "Latest Value", "1-Day Change %"]].copy()
            display_df["1-Day Change %"] = display_df["1-Day Change %"].map(lambda x: f"{x:+.2f}%")
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.info("Sector indices data is currently being populated.")

    with col_ai:
        st.markdown("#### 🧠 AI Market Intelligence")
        
        # Determine regime from NIFTY 50 and VIX
        nifty_meta = benchmark_data.get("NSE:NIFTY50")
        vix_meta = benchmark_data.get("NSE:INDIAVIX")
        
        vix_val = vix_meta["close"] if vix_meta else 15.0
        vix_status = "Elevated (>18)" if vix_val > 18 else ("Moderate (13-18)" if vix_val >= 13 else "Subdued (<13)")
        
        nifty_change = nifty_meta["change_pct"] if nifty_meta else 0.0
        if nifty_change > 0.5:
            trend_label = "Bullish Expansion"
            trend_color = "#00b386"
        elif nifty_change < -0.5:
            trend_label = "Bearish Pullback"
            trend_color = "#eb5b3c"
        else:
            trend_label = "Neutral / Sideways Consolidation"
            trend_color = "#64748b"

        st.markdown(
            f"""
            <div class="groww-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 0.85rem; font-weight: 600; color: #64748b;">ESTIMATED REGIME</span>
                    <span class="tag-pill" style="color: {trend_color}; font-weight: 700;">{trend_label}</span>
                </div>
                <div style="font-size: 0.9rem; line-height: 1.5; color: #334155; margin-bottom: 12px;">
                    Market structure on NIFTY 50 indicates <strong>{trend_label}</strong> with volatility indexed at 
                    <strong>{vix_val:.2f} ({vix_status})</strong>. Statistical models show low directional predictability 
                    relative to transaction costs.
                </div>
                <div style="background-color: #f8fafc; border-radius: 8px; padding: 10px; margin-bottom: 10px;">
                    <div style="font-size: 0.75rem; font-weight: 600; color: #64748b;">RESEARCH VERDICT</div>
                    <div style="font-weight: 700; color: #b45309; font-size: 0.95rem;">
                        NO STATISTICAL EDGE DEMONSTRATED • DEFAULT: NO TRADE
                    </div>
                </div>
                <div style="font-size: 0.8rem; color: #64748b;">
                    • <strong>Primary Risk</strong>: Adverse slippage and statutory STT on choppy sessions.<br>
                    • <strong>Recommendation</strong>: Wait for confirmed multi-timeframe structural breakout or trade high-conviction paper setups only.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 3. Watchlist Preview
    st.markdown("#### ⭐ Watchlist Overview")
    watchlist_items = watchlist_mgr.get_watchlist()
    
    if not watchlist_items:
        st.info("Your watchlist is empty. Visit the Explore page to add stocks.")
    else:
        # Display top 6 items in clean cards
        wl_cols = st.columns(3)
        for idx, item in enumerate(watchlist_items[:6]):
            col_target = wl_cols[idx % 3]
            sym = item.symbol
            inst_id = f"NSE:{sym}"
            
            # Fetch latest metrics
            m = get_latest_benchmark_metrics(candle_store, inst_id, exchange=item.exchange.value)
            with col_target:
                price_str = f"₹{m['close']:,.2f}" if m else "N/A"
                if m:
                    chg_pct = m["change_pct"]
                    is_pos = chg_pct >= 0
                    sign = "+" if is_pos else ""
                    cls = "badge-pos" if is_pos else "badge-neg"
                    badge_html = f'<span class="{cls}">{sign}{chg_pct:.2f}%</span>'
                else:
                    badge_html = '<span class="badge-neutral">Historical</span>'

                st.markdown(
                    f"""
                    <div class="groww-card" style="margin-bottom: 12px; padding: 14px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                            <span style="font-weight: 700; font-size: 1.05rem;">{sym}</span>
                            <span class="tag-pill">{item.exchange.value}</span>
                        </div>
                        <div style="font-size: 0.78rem; color: #64748b; margin-bottom: 6px;">{item.description or sym}</div>
                        <div style="display: flex; justify-content: space-between; align-items: baseline;">
                            <span style="font-weight: 700; font-size: 1.2rem;">{price_str}</span>
                            {badge_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"View {sym}", key=f"home_view_wl_{sym}_{idx}", use_container_width=True):
                    st.session_state["selected_symbol"] = sym
                    st.session_state["selected_exchange"] = item.exchange.value
                    if stock_page is not None:
                        st.switch_page(stock_page)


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
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Home", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    reg = InstrumentRegistry(DATABASE_PATH)
    cs = ParquetCandleStore(PROCESSED_DATA_DIR)
    discovery = GlobalStockDiscoveryEngine(registry=reg, candle_store=cs)
    wl = WatchlistManager()
    render_home_page(candle_store=cs, watchlist_mgr=wl, discovery_engine=discovery)

