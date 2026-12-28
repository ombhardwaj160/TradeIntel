"""Stock lookup shared by the scanner and stock detail."""

import re

import streamlit as st

TICKER_PATTERN = re.compile(r"[A-Z0-9][A-Z0-9&._-]{0,29}")


def render_stock_search(discovery, key):
    """Resolve company names locally and allow exact provider tickers as a fallback."""
    with st.form(f"{key}_form", border=False):
        field, action = st.columns([4, 1], vertical_alignment="bottom")
        query = field.text_input("Search stocks", placeholder="Company name, NSE ticker, or BSE:SYMBOL",
                                 key=f"{key}_input", label_visibility="collapsed")
        submitted = action.form_submit_button("Search", type="primary", width="stretch")
    results_key = f"{key}_results"
    if submitted:
        st.session_state.pop(results_key, None)
        query = query.strip().upper()
        if not query:
            return None
        exchange = "NSE"
        ticker = query
        explicit_exchange = False
        if query.startswith(("NSE:", "BSE:")):
            exchange, ticker = query.split(":", 1)
            ticker = ticker.strip()
            explicit_exchange = True
        elif query.endswith((".NS", ".BO")):
            exchange = {"NS": "NSE", "BO": "BSE"}[query[-2:]]
            ticker = query[:-3]
            explicit_exchange = True
        if not ticker:
            st.info("Enter a ticker after the exchange prefix.")
            return None

        matches = []
        if exchange == "NSE":
            for row in discovery.list_nse_equities():
                symbol = row["symbol"]
                name = row["name"]
                if symbol == ticker:
                    return exchange, symbol, name
                if ticker in symbol or ticker in name.upper():
                    matches.append((exchange, symbol, name))
        elif TICKER_PATTERN.fullmatch(ticker):
            return exchange, ticker, ticker

        if explicit_exchange and TICKER_PATTERN.fullmatch(ticker):
            return exchange, ticker, ticker
        if matches:
            matches.sort(key=lambda row: (not row[1].startswith(ticker), row[1]))
            st.session_state[results_key] = matches
        elif TICKER_PATTERN.fullmatch(ticker):
            return exchange, ticker, ticker
        else:
            st.info("No matching company. Try a shorter name or the exact exchange ticker.")

    if results := st.session_state.get(results_key):
        with st.form(f"{key}_results_form", border=False):
            match = st.selectbox("Matching stocks", results, format_func=lambda row: f"{row[1]}  |  {row[2]}")
            opened = st.form_submit_button("Open stock", type="primary")
        if opened:
            st.session_state.pop(results_key, None)
            return match
    return None
