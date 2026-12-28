"""Watchlist prices, actions and comparison on common sessions."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.schemas import Exchange
from src.dashboard.market_workspace import completed_session, price_inventory_signature, quote_snapshot


def render_watchlist_page(candle_store, watchlist_mgr, stock_page=None, manifests=None):
    st.title("Watchlist")
    st.caption("Save a stock from its detail page. Open any saved stock to refresh its prices and outlook.")
    items = watchlist_mgr.get_watchlist()
    if not items:
        st.info("Your watchlist is empty. Search for a stock above and choose Add to watchlist.")
        return
    quotes = quote_snapshot(price_inventory_signature(candle_store), completed_session(), candle_store, manifests) if manifests else []
    by_key = {(row["exchange"], row["symbol"]): row for row in quotes}
    histories = {}
    for item in items:
        exchange, symbol = item.exchange.value, item.symbol
        instrument = f"{exchange}:{symbol}"
        row = by_key.get((exchange, symbol))
        with st.container(border=True):
            company, price, detail, remove = st.columns([3, 2, 1, 1], vertical_alignment="center")
            company.markdown(f"**{symbol}**")
            company.caption(f"{item.description or symbol} · {exchange}")
            if row:
                price.markdown(f"**₹{row['price']:,.2f}**  {row['change']:+.2f}%")
                price.caption(f"As of {row['date']:%d %b %Y}")
            else:
                price.caption("Price history needed")
            if detail.button("Open", key=f"watch_open_{instrument}", width="stretch") and stock_page is not None:
                st.session_state.stock_handoff = (exchange, symbol, item.description or symbol)
                st.switch_page(stock_page)
            if remove.button("Remove", key=f"watch_remove_{instrument}", width="stretch"):
                watchlist_mgr.remove_symbol(symbol, Exchange(exchange))
                st.rerun()
        try:
            df = candle_store.load_candles(instrument, "1d", exchange)
            if not df.empty:
                df = df.loc[df["timestamp"].dt.date <= completed_session()]
                histories[instrument] = df.set_index("timestamp")["close"]
        except (ValueError, OSError):
            continue
    st.subheader("Compare stock performance")
    selected = st.multiselect("Choose stocks to compare", list(histories), default=list(histories)[:2], max_selections=4)
    if len(selected) < 2:
        st.caption("Choose at least two stocks with price history.")
        return
    window = st.radio("Comparison range", ["1M", "3M", "1Y"], index=1, horizontal=True)
    prices = pd.concat([histories[key].rename(key) for key in selected], axis=1, join="inner").dropna()
    prices = prices.tail({"1M":21, "3M":63, "1Y":252}[window])
    if len(prices) < 2:
        st.info("These stocks need at least two common price dates.")
        return
    returns = (prices / prices.iloc[0] - 1) * 100
    fig = go.Figure()
    for column in returns:
        fig.add_trace(go.Scatter(x=returns.index, y=returns[column], name=column))
    fig.update_layout(template="plotly_white", height=330, yaxis_title="Return (%)",
                      margin=dict(l=15, r=15, t=15, b=15), legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(f"All lines start on {prices.index[0]:%d %b %Y} and end on {prices.index[-1]:%d %b %Y}.")
