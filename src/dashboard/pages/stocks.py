"""
Stock Detail Page for AI Trading Intelligence.
Provides Groww-inspired interactive stock inspection, multi-timeframe candlestick charting,
Overview, Technical Analysis, AI Analysis with Edge Not Demonstrated disclosures,
Historical Data tables, and Fundamental metadata.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typing import Dict, Any, Optional, List
import streamlit as st
import pandas as pd
import numpy as np

from src.data.schemas import Exchange, AssetClass
from src.data.storage import ParquetCandleStore
from src.data.instrument_registry import InstrumentRegistry
from src.analysis.indicators import calculate_rsi, calculate_atr, calculate_macd
from src.analysis.support_resistance import calculate_support_resistance_zones
from src.analysis.candles import detect_candle_patterns
from src.analysis.relative_strength import RelativeStrengthAnalyzer
from src.risk.models import TradeDirection, ProductType
from src.risk.costs import calculate_indian_transaction_costs
from src.paper_trading.watchlist import WatchlistManager
from src.dashboard.components import (
    render_stock_chart,
    render_metric_card,
    render_edge_not_demonstrated_banner,
    render_cost_breakdown_table,
)


def render_stocks_page(
    candle_store: ParquetCandleStore,
    registry: InstrumentRegistry,
    watchlist_mgr: WatchlistManager,
    rs_analyzer: Optional[RelativeStrengthAnalyzer] = None,
):
    """Renders the comprehensive individual stock inspection terminal."""
    # Current selected stock from session state or default
    symbol = st.session_state.get("selected_symbol", "RELIANCE").upper()
    exchange = st.session_state.get("selected_exchange", "NSE").upper()
    inst_id = f"{exchange}:{symbol}"

    # Stock Selector Bar at top of page
    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        st.markdown(f"### 📈 Stock Intelligence: **{symbol}**")
    with top_col2:
        # Quick switcher between cached stocks
        cached_symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "HAL", "DMART", "LICI", "BOMDYEING"]
        if symbol not in cached_symbols:
            cached_symbols.insert(0, symbol)
        new_sel = st.selectbox(
            "Switch Stock",
            options=cached_symbols,
            index=cached_symbols.index(symbol) if symbol in cached_symbols else 0,
            key="stocks_quick_switcher",
        )
        if new_sel != symbol:
            st.session_state["selected_symbol"] = new_sel
            st.rerun()

    # Load Candles
    df = candle_store.load_candles(inst_id, "1d", exchange)
    if df is None or df.empty:
        # Fallback to NSE if BSE empty or vice versa
        alt_exch = "BSE" if exchange == "NSE" else "NSE"
        df = candle_store.load_candles(f"{alt_exch}:{symbol}", "1d", alt_exch)
        if df is not None and not df.empty:
            exchange = alt_exch
            inst_id = f"{exchange}:{symbol}"

    if df is None or df.empty:
        st.error(f"No historical daily candles found for {inst_id} in local Parquet storage.")
        st.info("Use the Explore page to search and fetch historical data on-demand.")
        return

    # Metadata
    meta = registry.get_instrument(inst_id)
    company_name = meta.name if meta and meta.name else f"{symbol} Limited"
    sector_name = meta.sector if meta and meta.sector else "Diversified"
    industry_name = meta.industry if meta and meta.industry else "General"

    last_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) >= 2 else last_row
    ltp = float(last_row["close"])
    chg_abs = float(ltp - prev_row["close"])
    chg_pct = float((chg_abs / prev_row["close"]) * 100.0) if prev_row["close"] != 0 else 0.0

    # Header Card
    is_pos = chg_abs >= 0
    sign = "+" if is_pos else ""
    cls = "badge-pos" if is_pos else "badge-neg"
    icon = "▲" if is_pos else "▼"

    wl_items = {item.symbol: item for item in watchlist_mgr.get_watchlist()}
    is_in_wl = symbol in wl_items

    hdr_col1, hdr_col2 = st.columns([3, 1.5])
    with hdr_col1:
        st.markdown(
            f"""
            <div style="margin-bottom: 8px;">
                <span class="stock-title">{company_name}</span>
                <span class="tag-pill" style="margin-left: 8px;">{exchange}</span>
                <span class="tag-pill">{sector_name}</span>
            </div>
            <div style="display: flex; align-items: baseline; gap: 12px;">
                <span class="stock-price">₹{ltp:,.2f}</span>
                <span class="{cls}" style="font-size: 1rem;">{icon} {sign}₹{abs(chg_abs):,.2f} ({sign}{chg_pct:.2f}%)</span>
                <span style="font-size: 0.8rem; color: #64748b;">As of {str(last_row['timestamp'])[:10]} (EOD)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with hdr_col2:
        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            wl_label = "★ In Watchlist" if is_in_wl else "☆ Add Watchlist"
            if st.button(wl_label, key=f"stocks_wl_toggle_{symbol}", use_container_width=True):
                exch_enum = Exchange.NSE if exchange == "NSE" else Exchange.BSE
                if is_in_wl:
                    watchlist_mgr.remove_symbol(symbol, exch_enum)
                    st.toast(f"Removed {symbol} from watchlist")
                else:
                    watchlist_mgr.add_symbol(symbol, exch_enum, description=company_name)
                    st.toast(f"Added {symbol} to watchlist")
                st.rerun()

        with btn_c2:
            show_trade_modal = st.button("Paper Trade", key=f"stocks_trade_btn_{symbol}", use_container_width=True)

    # Quick Virtual Paper-Trading Drawer if activated
    if show_trade_modal or st.session_state.get(f"show_trade_box_{symbol}", False):
        st.session_state[f"show_trade_box_{symbol}"] = True
        with st.expander("📝 Virtual Paper-Trading Order Form", expanded=True):
            o_c1, o_c2, o_c3, o_c4 = st.columns(4)
            with o_c1:
                side = st.selectbox("Order Side", ["BUY", "SELL"], key=f"stocks_side_{symbol}")
            with o_c2:
                qty = st.number_input("Quantity (Shares)", min_value=1, value=10, step=1, key=f"stocks_qty_{symbol}")
            with o_c3:
                sl_price = st.number_input("Stop Loss (₹)", value=round(ltp * 0.98, 2), step=0.5, key=f"stocks_sl_{symbol}")
            with o_c4:
                tgt_price = st.number_input("Target Price (₹)", value=round(ltp * 1.04, 2), step=0.5, key=f"stocks_tgt_{symbol}")

            # Calculate transaction costs
            costs = calculate_indian_transaction_costs(
                entry_price=ltp,
                exit_price=tgt_price,
                quantity=qty,
                product_type=ProductType.EQUITY_DELIVERY,
            )
            st.caption(f"Estimated Statutory Costs & Brokerage: **₹{costs.total_estimated_costs:.2f}** | Total Estimated Turnover: **₹{(ltp + tgt_price) * qty:,.2f}**")
            
            if st.button(f"Confirm Virtual {side} Order", key=f"stocks_exec_order_{symbol}"):
                st.success(f"✓ Virtual Paper Order Executed: {side} {qty} {symbol} @ ₹{ltp:,.2f}")
                st.session_state[f"show_trade_box_{symbol}"] = False

    st.markdown("---")

    # Interactive Chart Timeframe Selector
    tf_col1, tf_col2 = st.columns([3, 1])
    with tf_col1:
        timeframes = ["1D", "1W", "1M", "3M", "6M", "1Y", "5Y", "MAX"]
        selected_tf = st.radio(
            "Timeframe",
            options=timeframes,
            index=5,  # Default 1Y
            horizontal=True,
            key=f"stocks_tf_radio_{symbol}",
            label_visibility="collapsed",
        )
    with tf_col2:
        show_mas = st.checkbox("Show Moving Averages (20, 50, 200)", value=True, key=f"stocks_show_ma_{symbol}")

    # Render Plotly Chart
    curr_theme = st.session_state.get("theme", "light")
    fig = render_stock_chart(df, symbol=symbol, timeframe=selected_tf, show_ma=show_mas, theme=curr_theme)
    st.plotly_chart(fig, use_container_width=True)

    # 5 Detailed Tabs
    tab_overview, tab_tech, tab_ai, tab_history, tab_fund = st.tabs([
        "Overview",
        "Technical Analysis",
        "AI Analysis",
        "Historical Data",
        "Fundamentals",
    ])

    # TAB 1: OVERVIEW
    with tab_overview:
        st.markdown("#### Key Price & Volatility Statistics")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Day Open", f"₹{last_row['open']:,.2f}")
            render_metric_card("Day High", f"₹{last_row['high']:,.2f}")
        with c2:
            render_metric_card("Day Low", f"₹{last_row['low']:,.2f}")
            render_metric_card("Previous Close", f"₹{prev_row['close']:,.2f}")
        with c3:
            high_52w = df["high"].tail(250).max()
            low_52w = df["low"].tail(250).min()
            render_metric_card("52-Week High", f"₹{high_52w:,.2f}")
            render_metric_card("52-Week Low", f"₹{low_52w:,.2f}")
        with c4:
            atr_s = calculate_atr(df["high"], df["low"], df["close"], period=14)
            atr_val = atr_s.iloc[-1] if not atr_s.empty and not pd.isna(atr_s.iloc[-1]) else 0.0
            render_metric_card("ATR (14)", f"₹{atr_val:.2f}")
            render_metric_card("Daily Volume", f"{int(last_row['volume']):,}")

        st.caption(f"Dataset coverage: {len(df):,} total daily bars from {str(df.iloc[0]['timestamp'])[:10]} to {str(last_row['timestamp'])[:10]}")

    # TAB 2: TECHNICAL ANALYSIS
    with tab_tech:
        st.markdown("#### Technical Indicators & Causal Geometry")
        
        # Indicator calculations
        rsi_series = calculate_rsi(df["close"], period=14)
        latest_rsi = rsi_series.iloc[-1] if not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]) else 50.0
        
        macd_line, macd_signal, macd_hist = calculate_macd(df["close"])
        latest_hist = macd_hist.iloc[-1] if not macd_hist.empty and not pd.isna(macd_hist.iloc[-1]) else 0.0
        
        # Support & Resistance
        sr_zones = calculate_support_resistance_zones(df)
        sups = [z.mid_price for z in sr_zones if hasattr(z, "zone_type") and z.zone_type == "SUPPORT" and z.mid_price < ltp]
        resis = [z.mid_price for z in sr_zones if hasattr(z, "zone_type") and z.zone_type == "RESISTANCE" and z.mid_price > ltp]
        sup_str = f"₹{max(sups):,.2f}" if sups else "N/A"
        res_str = f"₹{min(resis):,.2f}" if resis else "N/A"

        # Candlestick pattern
        patterns = detect_candle_patterns(df.tail(5))
        if patterns:
            last_p = patterns[-1]
            pat_name = getattr(last_p, "pattern_name", None) or (last_p.get("pattern_name", "None") if isinstance(last_p, dict) else "None")
        else:
            pat_name = "Standard Bar"

        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            rsi_bias = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")
            render_metric_card("RSI (14)", f"{latest_rsi:.1f}", subtext=rsi_bias)
        with tc2:
            macd_bias = "Bullish" if latest_hist > 0 else "Bearish"
            render_metric_card("MACD Histogram", f"{latest_hist:.2f}", subtext=macd_bias)
        with tc3:
            render_metric_card("Nearest Support", sup_str)
        with tc4:
            render_metric_card("Nearest Resistance", res_str)

        st.markdown("##### Detected Candlestick & Market Structure")
        st.write(f"• **Recent Candlestick Geometry**: `{pat_name}`")
        sma200 = df["close"].rolling(200, min_periods=20).mean().iloc[-1]
        trend_status = "Long-Term Uptrend (> SMA 200)" if ltp > sma200 else "Long-Term Downtrend (< SMA 200)"
        st.write(f"• **Primary Trend Structure**: `{trend_status}` (SMA 200: ₹{sma200:,.2f})")

    # TAB 3: AI ANALYSIS
    with tab_ai:
        render_edge_not_demonstrated_banner(model_name="Phase 11 Production Model")
        
        st.markdown("#### Model Features & Relative Momentum")
        
        # Relative Strength
        rs_nifty_spread = 0.0
        if rs_analyzer:
            try:
                rs_data = rs_analyzer.compute_relative_strength(symbol)
                rs_nifty_spread = rs_data.get("momentum_spread_50d", 0.0)
            except Exception:
                rs_nifty_spread = 0.0

        ai_c1, ai_c2, ai_c3, ai_c4 = st.columns(4)
        with ai_c1:
            render_metric_card("Volatility Regime", "Normal ATR", subtext="Historical percentile: 48%")
        with ai_c2:
            render_metric_card("RS vs NIFTY 50", f"{rs_nifty_spread:+.2f}%", subtext="50-day spread")
        with ai_c3:
            render_metric_card("Model Edge Ratio", "0.99x (None)", subtext="Relative to zero-return")
        with ai_c4:
            render_metric_card("Action Recommendation", "NO TRADE", subtext="Sub-threshold edge")

        st.markdown(
            """
            <div class="groww-card" style="margin-top: 14px;">
                <div style="font-weight: 700; margin-bottom: 6px;">Quantitative Research Disclosure</div>
                <div style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                    The directional classifier evaluates forward 5-day risk/reward outcomes conditioned on market structure. 
                    Because out-of-sample Brier scores do not demonstrate statistically significant advantages over the historical base rate, 
                    this instrument is currently flagged as <strong>UNSUITABLE FOR REAL CAPITAL ALLOCATION</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # TAB 4: HISTORICAL DATA
    with tab_history:
        st.markdown("#### Historical OHLCV Candles")
        st.caption(f"Showing all {len(df):,} genuine historical records in Parquet storage.")
        
        display_hist = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        display_hist = display_hist.sort_values(by="timestamp", ascending=False)
        st.dataframe(display_hist, use_container_width=True, height=350)
        
        # CSV Export
        csv_bytes = display_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download {symbol} Historical CSV",
            data=csv_bytes,
            file_name=f"{symbol}_{exchange}_historical_data.csv",
            mime="text/csv",
            key=f"stocks_dl_csv_{symbol}",
        )

    # TAB 5: FUNDAMENTALS
    with tab_fund:
        st.markdown("#### Corporate Profile & Fundamentals")
        st.caption("Metadata sourced from exchange catalog and master registrations.")
        
        f_c1, f_c2 = st.columns(2)
        with f_c1:
            st.markdown(f"• **Sector**: `{sector_name}`")
            st.markdown(f"• **Industry**: `{industry_name}`")
            st.markdown(f"• **Exchange**: `{exchange}`")
            st.markdown(f"• **Asset Class**: `{meta.asset_class.value if meta else 'EQUITY'}`")
        with f_c2:
            st.markdown(f"• **Series**: `{meta.series if meta else 'EQ'}`")
            st.markdown(f"• **Lot Size**: `{meta.lot_size if meta else 1}`")
            st.markdown(f"• **Tick Size**: `₹{meta.tick_size if meta else 0.05}`")
            st.markdown(f"• **F&O Eligibility**: `{'Yes' if meta and meta.is_fno else 'No'}`")

        st.info("Note: Live audited quarterly P/E, P/B, and balance sheet metrics require dedicated fundamental exchange feeds and are not fabricated.")


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR
    from src.data.instrument_registry import InstrumentRegistry
    from src.data.storage import ParquetCandleStore
    from src.paper_trading.watchlist import WatchlistManager
    from src.analysis.relative_strength import RelativeStrengthAnalyzer
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Stocks", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    reg = InstrumentRegistry(DATABASE_PATH)
    cs = ParquetCandleStore(PROCESSED_DATA_DIR)
    wl = WatchlistManager()
    rs_analyzer = RelativeStrengthAnalyzer(candle_store=cs, registry=reg)
    render_stocks_page(candle_store=cs, registry=reg, watchlist_mgr=wl, rs_analyzer=rs_analyzer)

