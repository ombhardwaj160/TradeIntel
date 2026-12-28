"""Auto-refreshing intraday candles from the existing price provider."""

from datetime import datetime, timedelta
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.data.providers.base import FetchRequest
from src.data.providers.yahoo import YahooFinanceProvider
from src.data.schemas import Exchange, AssetClass, Timeframe
from src.dashboard.components import render_stock_chart
from src.operations.calendar import IST, NSEMarketCalendar, NSE_REGULAR_OPEN, NSE_REGULAR_CLOSE


def market_is_open(now):
    return (NSEMarketCalendar.is_trading_session(now.date())
            and NSE_REGULAR_OPEN <= now.time() <= NSE_REGULAR_CLOSE)


@st.cache_resource
def intraday_provider():
    return YahooFinanceProvider()


@st.cache_data(show_spinner=False, max_entries=120)
def load_intraday(symbol, exchange, interval, refresh_slot):
    now = datetime.now(IST)
    result = intraday_provider().fetch_ohlcv(FetchRequest(
        symbol=symbol, exchange=Exchange(exchange), asset_class=AssetClass.EQUITY,
        timeframe=Timeframe(interval), start_date=now.date() - timedelta(days=5),
        end_date=now.date(),
    ), max_retries=1)
    df = result.df.copy()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(IST)
        columns = ["open", "high", "low", "close", "volume"]
        valid = np.isfinite(df[columns].to_numpy(dtype=float)).all(axis=1)
        valid &= (df[["open", "high", "low", "close"]] > 0).all(axis=1) & (df["volume"] >= 0)
        valid &= (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        valid &= (df["low"] <= df[["open", "close", "high"]].min(axis=1))
        df = df.loc[valid & (df["timestamp"] <= now)].sort_values("timestamp").drop_duplicates("timestamp")
    return df


def render_intraday_chart(symbol, exchange, previous_close):
    instrument = f"{exchange}:{symbol}"
    settings, control = st.columns([3, 2])
    interval = settings.radio("Candle interval", ["1m", "5m", "15m"], horizontal=True, key=f"live_interval_{instrument}")
    auto = control.toggle("Auto-refresh every 30 seconds", value=True, key=f"live_auto_{instrument}")
    period = 30 if auto and market_is_open(datetime.now(IST)) else None

    @st.fragment(run_every=period)
    def chart():
        now = datetime.now(IST)
        opened = market_is_open(now)
        manual_key = f"intraday_refresh_{instrument}"
        if st.button("Refresh intraday chart", key=f"live_refresh_{instrument}"):
            st.session_state[manual_key] = st.session_state.get(manual_key, 0) + 1
        slot = str(int(time.time() // 30)) if opened and auto else now.date().isoformat()
        slot += f"_{st.session_state.get(manual_key, 0)}"
        try:
            with st.spinner("Loading intraday candles…"):
                df = load_intraday(symbol, exchange, interval, slot)
        except (ValueError, OSError, ConnectionError, RuntimeError):
            st.warning("Intraday feed unavailable. The daily chart is available under Daily history.")
            return
        if df.empty:
            st.info("The provider returned no intraday candles. Try another interval or use Daily history.")
            return
        last = df.iloc[-1]
        live_date = last["timestamp"].date()
        day = df.loc[df["timestamp"].dt.date == live_date]
        price = float(last["close"])
        delta = (price / previous_close - 1) * 100 if previous_close and previous_close > 0 else None
        st.metric("Last intraday price", f"₹{price:,.2f}", f"{delta:+.2f}%" if delta is not None else None)
        st.caption(f"Yahoo Finance · Delay unverified · Last candle {last['timestamp']:%d %b %Y %H:%M:%S} IST · "
                   f"Checked {now:%H:%M:%S} IST")
        age = (now - last["timestamp"]).total_seconds() / 60
        if opened and age > int(interval[:-1]) + 2:
            st.warning(f"Feed is stale by about {age:.0f} minutes. Auto-refresh will keep checking.")
        elif not opened:
            st.caption("Market closed · Showing the latest available session")
        else:
            st.caption("Market open · Refreshing every 30 seconds" if auto else "Auto-refresh paused")
        view = st.radio("Intraday range", ["Latest session", "Recent days"], horizontal=True,
                        key=f"live_range_{instrument}")
        kind = st.radio("Intraday chart type", ["Candles", "Line"], horizontal=True,
                        key=f"live_type_{instrument}")
        displayed = day if view == "Latest session" else df
        fig = render_stock_chart(displayed, symbol, "MAX", False, st.session_state.get("theme", "light"))
        if kind == "Line":
            trace = fig.data[0]
            fig.data = fig.data[1:]
            fig.add_trace(go.Scatter(x=trace.x, y=trace.close, name="Price",
                                    line=dict(color="#087f70", width=2)), row=1, col=1)
        fig.update_layout(height=420, showlegend=True, paper_bgcolor="rgba(0,0,0,0)",
                          legend=dict(orientation="h", y=1.15),
                          uirevision=f"{instrument}_{interval}_{view}_{kind}")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False},
                        key=f"intraday_plot_{instrument}")
    chart()
