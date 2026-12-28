"""
Reusable UI Components for AI Trading Intelligence Dashboard.
Contains chart builders, metric cards, banners, cost estimators, and navigation breadcrumbs.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime, date
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.risk.models import CostBreakdown


def render_system_posture_banner():
    """Renders the top system security and localhost posture bar."""
    st.markdown(
        """
        <div class="warning-banner" style="margin-top: -10px; margin-bottom: 20px;">
            <strong>🔒 Private Quantitative Intelligence</strong> • Bound to <code>127.0.0.1:8501</code> • 
            <strong>ANALYSIS & PAPER-TRADING ONLY</strong> • Zero Live Broker Endpoints • Offline First
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_edge_not_demonstrated_banner(model_name: str = "Forecasting Engine"):
    """Displays the mandatory forensic research verdict banner."""
    st.markdown(
        f"""
        <div class="verdict-banner">
            <strong>⚠️ RESEARCH VERDICT: EDGE NOT DEMONSTRATED ({model_name})</strong><br>
            Forensic out-of-sample audits confirm the Ridge regression and directional models do not outperform 
            the zero-return baseline after realistic transaction costs. Predictions and target levels are statistical 
            estimates for research only, not guaranteed trade signals.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fno_unavailable_banner():
    """Displays the mandatory F&O market data limitation banner."""
    st.markdown(
        """
        <div class="notice-banner">
            <strong>ℹ️ MARKET DATA STATUS: F&O CONTRACT SPECIFICATIONS ONLY</strong><br>
            Live options chains, Open Interest (OI), Implied Volatility (IV), and Greeks are 
            <strong>DATA UNAVAILABLE</strong> because no genuine exchange options feed is connected. 
            All values shown are contract specifications and lot boundaries for research sizing only.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_benchmark_card(
    title: str,
    value: float,
    change_abs: float,
    change_pct: float,
    timestamp: str,
    status_label: str = "HISTORICAL",
):
    """Renders a Groww-style benchmark tile with movement badge."""
    is_pos = change_abs >= 0
    sign = "+" if is_pos else ""
    badge_class = "badge-pos" if is_pos else "badge-neg"
    icon = "▲" if is_pos else "▼"
    
    st.markdown(
        f"""
        <div class="benchmark-tile">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="benchmark-title">{title}</div>
                <span class="tag-pill">{status_label}</span>
            </div>
            <div class="benchmark-price">₹{value:,.2f}</div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="{badge_class}">{icon} {sign}{change_abs:,.2f} ({sign}{change_pct:.2f}%)</span>
                <span style="font-size: 0.72rem; color: #94a3b8;">{timestamp[:10]}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def slice_candles_by_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Slices historical candles according to standard retail timeframes."""
    if df is None or df.empty:
        return df

    tf_map = {
        "1D": 2,
        "1W": 5,
        "1M": 22,
        "3M": 66,
        "6M": 132,
        "1Y": 250,
        "5Y": 1250,
        "MAX": len(df),
    }
    
    bars = tf_map.get(timeframe.upper(), len(df))
    if bars >= len(df):
        return df
    return df.tail(bars).copy()


def render_stock_chart(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1Y",
    show_ma: bool = True,
    theme: str = "light",
) -> go.Figure:
    """
    Builds a clean, responsive retail candlestick and volume chart with moving averages.
    """
    chart_df = df.copy()
    for period in (20, 50, 200):
        chart_df[f"sma_{period}"] = chart_df["close"].rolling(period).mean()
    sub_df = slice_candles_by_timeframe(chart_df, timeframe)
    if sub_df is None or sub_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No historical chart data available", showarrow=False, font=dict(size=14))
        return fig

    # Theme colors
    is_dark = theme.lower() == "dark"
    bg_color = "#1e293b" if is_dark else "#ffffff"
    paper_bg = "#0f172a" if is_dark else "#f8fafc"
    grid_color = "#334155" if is_dark else "#f1f5f9"
    text_color = "#f8fafc" if is_dark else "#0f172a"
    up_color = "#00b386"
    down_color = "#eb5b3c"

    # Create subplot for Price + Volume
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )

    # 1. Candlestick
    fig.add_trace(
        go.Candlestick(
            x=sub_df["timestamp"],
            open=sub_df["open"],
            high=sub_df["high"],
            low=sub_df["low"],
            close=sub_df["close"],
            name=symbol,
            increasing_line_color=up_color,
            decreasing_line_color=down_color,
            increasing_fillcolor=up_color,
            decreasing_fillcolor=down_color,
        ),
        row=1,
        col=1,
    )

    # 2. Moving Averages
    if show_ma and sub_df["sma_20"].notna().any():
        sma20 = sub_df["sma_20"]
        fig.add_trace(
            go.Scatter(
                x=sub_df["timestamp"],
                y=sma20,
                mode="lines",
                name="SMA 20",
                line=dict(color="#3b82f6", width=1.5),
            ),
            row=1,
            col=1,
        )
    if show_ma and sub_df["sma_50"].notna().any():
        sma50 = sub_df["sma_50"]
        fig.add_trace(
            go.Scatter(
                x=sub_df["timestamp"],
                y=sma50,
                mode="lines",
                name="SMA 50",
                line=dict(color="#f59e0b", width=1.5),
            ),
            row=1,
            col=1,
        )
    if show_ma and sub_df["sma_200"].notna().any():
        sma200 = sub_df["sma_200"]
        fig.add_trace(
            go.Scatter(
                x=sub_df["timestamp"],
                y=sma200,
                mode="lines",
                name="SMA 200",
                line=dict(color="#8b5cf6", width=1.5),
            ),
            row=1,
            col=1,
        )

    # 3. Volume
    vol_colors = [
        up_color if c >= o else down_color
        for c, o in zip(sub_df["close"], sub_df["open"])
    ]
    fig.add_trace(
        go.Bar(
            x=sub_df["timestamp"],
            y=sub_df["volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.6,
        ),
        row=2,
        col=1,
    )

    # Layout styling
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=paper_bg,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        font=dict(family="Inter, sans-serif", color=text_color, size=11),
        showlegend=False,
        height=450,
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=False,
        side="right",
    )

    return fig


def render_metric_card(label: str, value: Any, subtext: Optional[str] = None, change_pct: Optional[float] = None):
    """Render metric values with Streamlit components, including empty samples."""
    text = str(value)
    no_trades = "NO COMPLETED TRADES" in text.upper()
    display = "—" if text.upper().startswith("N/A") else text
    with st.container(border=True):
        st.caption(label)
        st.markdown(f"**{display}**")
        if change_pct is not None:
            st.caption(f"{change_pct:+.2f}%")
        if no_trades:
            st.caption("No completed trades")
        if subtext:
            st.caption(subtext)


def render_cost_breakdown_table(costs: CostBreakdown):
    """Renders an itemized Indian transaction cost table."""
    data = [
        ("Brokerage (Flat)", f"₹{costs.brokerage:.2f}"),
        ("Securities Transaction Tax (STT)", f"₹{costs.stt_ctt:.2f}"),
        ("Exchange Turnover Charges", f"₹{costs.exchange_turnover_charges:.2f}"),
        ("Goods & Services Tax (GST 18%)", f"₹{costs.gst:.2f}"),
        ("SEBI Turnover Charges", f"₹{costs.sebi_charges:.2f}"),
        ("Stamp Duty", f"₹{costs.stamp_duty:.2f}"),
        ("Estimated Slippage", f"₹{costs.estimated_slippage:.2f}"),
        ("Total Estimated Transaction Cost", f"₹{costs.total_estimated_costs:.2f}"),
    ]
    df = pd.DataFrame(data, columns=["Fee / Statutory Levy", "Amount (INR)"])
    st.table(df)
