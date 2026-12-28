from datetime import datetime, timedelta
import logging

import pandas as pd
import streamlit as st

from src.analysis.market_regime import MarketRegime
from src.analysis.opportunity_ranker import FiveDayOpportunityRanker, OpportunityStatus
from src.dashboard.pages.stock_search import render_stock_search
from src.operations.calendar import IST, NSEMarketCalendar, NSE_EOD_SETTLEMENT

LOG = logging.getLogger(__name__)


def scan_equities(catalog, candle_store, now):
    session = now.date() - timedelta(days=now.time() < NSE_EOD_SETTLEMENT)
    while not NSEMarketCalendar.is_trading_session(session):
        session -= timedelta(days=1)

    ranker = FiveDayOpportunityRanker(candle_store)
    regimes = {}
    rows = []
    for item in catalog:
        row = {**item, "data": "Missing", "status": "No setup", "timestamp": None,
               "score": None, "setup": None}
        rows.append(row)
        try:
            candles = candle_store.load_candles(f"NSE:{item['symbol']}", "1d", "NSE")
            if candles.empty:
                continue
            candles = candles.loc[candles["timestamp"].dt.date <= session].tail(250)
            if candles.empty:
                continue
            timestamp = candles.iloc[-1]["timestamp"]
            row["timestamp"] = timestamp
            row["data"] = "Stale" if timestamp.date() < session else "Current"
            as_of = timestamp.date()
            if as_of not in regimes:
                regimes[as_of] = ranker.regime_classifier.classify_regime(as_of_date=as_of)
            regime = regimes[as_of]
            if row["data"] == "Current" and regime.as_of_date != session.isoformat():
                row["data"] = "Stale benchmark"
            card = ranker.evaluate_stock(
                item["symbol"], item["name"], item["sector"], macro_regime=regime,
                stock_candles=candles,
            )
            row["score"] = card.composite_score
            if card.status == OpportunityStatus.INSUFFICIENT_DATA:
                row["data"] += " / insufficient history"
                continue
            setup = card.trade_setup
            valid_levels = 0 < setup.stop_loss < setup.current_price < setup.entry_high < setup.target_1
            if (card.status == OpportunityStatus.AVOID or not valid_levels or
                (card.status == OpportunityStatus.STRONG_CANDIDATE and regime.regime in
                 (MarketRegime.STRONG_BEARISH, MarketRegime.HIGH_VOLATILITY_UNCERTAIN))):
                row["status"] = "Invalid"
                row["reason"] = ("The score or market regime failed the strategy gate."
                                 if valid_levels else "The calculated price levels are out of order.")
            elif card.status == OpportunityStatus.STRONG_CANDIDATE:
                row["status"] = "Waiting for trigger"
                row["setup"] = setup
            elif card.status == OpportunityStatus.WATCH:
                row["status"] = "Worth watching"
        except (ValueError, OSError, KeyError, TypeError, ArithmeticError):
            LOG.exception("Could not scan %s", item["symbol"])
            row["data"] = "Unreadable"
    return rows, session


def render_scanner(discovery, candle_store, manifest_manager, paper_page, title, forecast_page=None):
    st.title(title)
    st.subheader("Market scanner")
    st.caption("NSE equity scanner · Daily candles · Five-session research horizon")
    from src.dashboard.market_workspace import completed_session
    if "equity_scan" in st.session_state and st.session_state.equity_scan[1] != completed_session():
        st.session_state.pop("equity_scan")
    if st.button("Scan price history", type="primary"):
        with st.spinner("Scanning the local NSE catalog…"):
            st.session_state.equity_scan = scan_equities(
                discovery.list_nse_equities(), candle_store, datetime.now(IST)
            )
    if "equity_scan" in st.session_state:
        rows, session = st.session_state.equity_scan
    else:
        from src.dashboard.market_workspace import completed_session, price_inventory_signature, quote_snapshot
        session = completed_session()
        quotes = quote_snapshot(price_inventory_signature(candle_store), session, candle_store, manifest_manager)
        by_symbol = {row["symbol"]: row for row in quotes if row["exchange"] == "NSE"}
        rows = []
        for item in discovery.list_nse_equities():
            quote = by_symbol.get(item["symbol"])
            rows.append({**item, "status": "Not scanned", "score": None, "setup": None,
                         "timestamp": pd.Timestamp(quote["date"]) if quote else None,
                         "data": ("Current" if quote["date"] == session else "Stale") if quote else "Missing"})
        st.caption("Search all equities above. Run a scan to check trading setups in downloaded prices.")
    benchmark = manifest_manager.list_manifests("NSE:NIFTY50", "1d")
    if benchmark and benchmark[0].is_synthetic:
        st.warning("The latest NIFTY 50 daily manifest is tagged synthetic. Treat these rankings as practice.")
    scanned = sum(row["score"] is not None for row in rows)
    stale = sum(row["timestamp"] is not None and row["timestamp"].date() < session for row in rows)
    stale_benchmark = sum(row["data"].startswith("Stale benchmark") for row in rows)
    unavailable = sum(row["data"] in ("Missing", "Unreadable") for row in rows)
    st.caption(f"{len(rows):,} checked · {scanned:,} scanned with candles · {stale:,} stale candles · "
               f"{unavailable:,} missing or unreadable · Expected daily candle {session:%d %b %Y}")
    if stale_benchmark:
        st.caption(f"{stale_benchmark:,} with fresh stock candles and a stale benchmark.")
    labels = ["Worth watching", "Waiting for trigger", "Invalid", "No setup"]
    for column, label in zip(st.columns(len(labels)), labels):
        group = [row for row in rows if row["status"] == label]
        column.metric(label, len(group))
        if label != "No setup" and group:
            ranked = sorted(group, key=lambda row: row["score"], reverse=True)
            column.caption(", ".join(row["symbol"] for row in ranked[:3]))

    a, b, c, d = st.columns([2, 1, 1, 1])
    query = a.text_input("Search symbol or company").strip().casefold()
    status = b.selectbox("Setup status", ["All", *labels, "Not scanned"])
    sector = c.selectbox("Sector", ["All", *sorted({row["sector"] for row in rows})])
    data = d.selectbox("Data status", ["All", *sorted({row["data"] for row in rows})])
    eligible = st.checkbox("F&O-eligible equities only")
    matches = [
        row for row in rows
        if query in f"{row['symbol']} {row['name']}".casefold()
        and (status == "All" or row["status"] == status)
        and (sector == "All" or row["sector"] == sector)
        and (data == "All" or row["data"] == data)
        and (not eligible or row["is_fno"])
    ]
    if not matches:
        st.info("No equities match these filters.")
        return
    order = st.selectbox("Sort by", ["Available data first", "Symbol"])
    if order == "Available data first":
        matches.sort(key=lambda row: (row["timestamp"] is None, row["data"] != "Current",
                                     -(row["score"] or 0.0), row["symbol"]))
    size = st.selectbox("Rows per page", [25, 50, 100])
    page_count = (len(matches) + size - 1) // size
    page = st.number_input("Page", 1, page_count, key=f"scanner_page_{query}_{status}_{sector}_{data}_{eligible}_{size}")
    start = (page - 1) * size
    visible = matches[start:start + size]
    st.caption(f"Showing {start + 1}–{start + len(visible)} of {len(matches):,}")
    st.dataframe(pd.DataFrame([
        {"Symbol": row["symbol"], "Company": row["name"], "Sector": row["sector"],
         "Setup": row["status"], "Score": row["score"], "Data": row["data"],
         "Candle (IST)": candle_label(row["timestamp"]), "F&O": row["is_fno"]}
        for row in visible
    ]), hide_index=True)
    symbol = st.selectbox("Inspect a stock on this page", [row["symbol"] for row in visible])
    row = next(row for row in visible if row["symbol"] == symbol)
    st.subheader(f"{symbol} · {row['status']}")
    st.caption(f"1 day · {candle_label(row['timestamp'])} IST · {row['data']}")
    if forecast_page is not None and st.button(f"Open {symbol} chart and outlook"):
        st.session_state.stock_handoff = ("NSE", symbol, row["name"])
        st.switch_page(forecast_page)
    render_setup(row, paper_page)


def render_setup(row, paper_page):
    symbol = row["symbol"]
    if row["status"] == "Not scanned":
        st.info("Run Scan price history to check this stock, or open its chart and outlook.")
        return
    setup = row["setup"]
    if setup is None:
        st.write("No setup")
        if row.get("reason"):
            st.caption(row["reason"])
        return

    trigger = setup.current_price
    st.markdown(f"**Wait for a daily candle to close above ₹{trigger:,.2f}.**")
    risk = setup.entry_high - setup.stop_loss
    reward = setup.target_1 - setup.entry_high
    st.write(f"Entry zone above ₹{trigger:,.2f} up to ₹{setup.entry_high:,.2f} · "
             f"Stop-loss ₹{setup.stop_loss:,.2f} · Target ₹{setup.target_1:,.2f} · "
             f"Risk-to-reward 1:{reward / risk:.2f} at the top of the zone")
    st.write(f"Cancel if price reaches ₹{setup.stop_loss:,.2f} before entry, "
             "the confirming close exceeds the entry zone, or the next daily candle fails to confirm.")
    if row["data"] != "Current":
        st.warning("Historical setup. The current trigger state is unknown.")
    if st.button("Load setup in Paper Trading"):
        st.session_state.paper_draft = {
            "symbol": symbol, "entry": setup.entry_high, "stop": setup.stop_loss,
            "target": setup.target_1, "trigger": trigger,
            "timestamp": candle_label(row["timestamp"]),
        }
        st.switch_page(paper_page)


def candle_label(timestamp):
    return timestamp.strftime("%d %b %Y %H:%M") if timestamp is not None else "Unavailable"
