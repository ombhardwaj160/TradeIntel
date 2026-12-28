"""Persistent recent stocks and completed-session market snapshots."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import DATA_DIR
from src.operations.calendar import IST, NSEMarketCalendar, NSE_EOD_SETTLEMENT


def completed_session(now=None):
    now = now or datetime.now(IST)
    session = now.date() - timedelta(days=now.time() < NSE_EOD_SETTLEMENT)
    while not NSEMarketCalendar.is_trading_session(session):
        session -= timedelta(days=1)
    return session


class RecentStocks:
    def __init__(self, path=DATA_DIR / "recent_stocks.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS recent_stocks (
                exchange TEXT NOT NULL, symbol TEXT NOT NULL, name TEXT NOT NULL,
                viewed_at TEXT NOT NULL, PRIMARY KEY(exchange, symbol))""")

    def record(self, exchange, symbol, name):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO recent_stocks VALUES (?, ?, ?, ?)
                ON CONFLICT(exchange, symbol) DO UPDATE SET name=excluded.name, viewed_at=excluded.viewed_at""",
                (exchange, symbol, name, datetime.now(timezone.utc).isoformat()))

    def list(self, limit=12):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT * FROM recent_stocks ORDER BY viewed_at DESC LIMIT ?", (limit,))]


def price_inventory_signature(store):
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                 for exchange in ("NSE", "BSE")
                 for path in sorted((store.root_dir / exchange / "1d").glob("*.parquet")))


@st.cache_data(show_spinner=False, max_entries=8)
def quote_snapshot(signature, session, _store, _manifests):
    rows = []
    for filename, _, _ in signature:
        path = Path(filename)
        exchange = path.parent.parent.name
        symbol = path.stem.removeprefix(exchange + "_")
        instrument = f"{exchange}:{symbol}"
        try:
            df = _store.load_candles(instrument, "1d", exchange)
            df = df.loc[df["timestamp"].dt.date <= session]
            lineage = _manifests.list_manifests(instrument, "1d")
            if len(df) < 2 or not lineage or lineage[0].is_synthetic:
                continue
            last, prior = df.iloc[-1], df.iloc[-2]
            if float(prior["close"]) <= 0:
                continue
            rows.append({"exchange": exchange, "symbol": symbol, "price": float(last["close"]),
                         "change": float((last["close"] / prior["close"] - 1) * 100),
                         "date": last["timestamp"].date(), "prior_date": prior["timestamp"].date(),
                         "volume": float(last["volume"])})
        except (ValueError, OSError, KeyError):
            continue
    return rows


def open_stock(exchange, symbol, name, page):
    st.session_state.stock_handoff = (exchange, symbol, name)
    st.session_state.selected_symbol = symbol
    st.session_state.selected_exchange = exchange
    st.switch_page(page)


def render_stock_rows(items, quotes, page, key, empty="No stocks yet. Search for a company above."):
    if not items:
        st.info(empty)
        return
    for item in items:
        exchange, symbol = item["exchange"], item["symbol"]
        quote = quotes.get((exchange, symbol))
        with st.container(border=True):
            title, price, action = st.columns([3, 2, 1], vertical_alignment="center")
            title.markdown(f"**{symbol}**")
            title.caption(f"{item.get('name') or symbol} · {exchange}")
            if quote:
                price.markdown(f"**₹{quote['price']:,.2f}**  {quote['change']:+.2f}%")
                price.caption(f"Close · {quote['date']:%d %b %Y}")
            else:
                price.caption("Price history needed")
            if action.button("Open", key=f"{key}_{exchange}_{symbol}", width="stretch"):
                open_stock(exchange, symbol, item.get("name") or symbol, page)


def render_market_home(discovery, store, manifests, watchlist, recent, stock_page, on_demand=None):
    st.title("Your market")
    session = completed_session()
    if on_demand is not None and st.button("Refresh watchlist prices"):
        failed = []
        progress = st.progress(0, text="Refreshing saved stocks…")
        items = watchlist.get_watchlist()
        for index, item in enumerate(items):
            result = on_demand.get_or_fetch(
                item.symbol, exchange=item.exchange, start_date=session - timedelta(days=3 * 366),
                end_date=session, force_refresh=True, name=item.description or None,
            )
            if result["status"] == "DATA_UNAVAILABLE":
                failed.append(f"{item.exchange.value}:{item.symbol}")
            progress.progress((index + 1) / len(items), text=f"Updated {index + 1} of {len(items)}")
        progress.empty()
        st.session_state.pop("equity_scan", None)
        if failed:
            st.warning("Some prices could not be refreshed: " + ", ".join(failed))
        elif items:
            st.success("Watchlist prices refreshed.")
    quotes = quote_snapshot(price_inventory_signature(store), session, store, manifests)
    by_key = {(row["exchange"], row["symbol"]): row for row in quotes}
    names = {row["symbol"]: row["name"] for row in discovery.list_nse_equities()}
    st.caption(f"Explore stocks, track your list and check a five-session outlook. Daily close data · {session:%d %b %Y}")
    benchmarks = [("NIFTY50", "Nifty 50"), ("BANKNIFTY", "Nifty Bank"), ("INDIAVIX", "India VIX")]
    for column, (symbol, label) in zip(st.columns(3), benchmarks):
        with column.container(border=True):
            row = by_key.get(("NSE", symbol))
            st.metric(label, f"{row['price']:,.2f}" if row else "Unavailable",
                      f"{row['change']:+.2f}%" if row else None)
            st.caption(f"As of {row['date']:%d %b}" if row else "Refresh market data to load this index")

    recent_tab, watch_tab, gain_tab, loss_tab = st.tabs(["Recently viewed", "Watchlist", "Gainers", "Losers"])
    with recent_tab:
        render_stock_rows(recent.list(6), by_key, stock_page, "home_recent",
                          "Search for a stock to see its chart and outlook. Your recent stocks will appear here.")
    with watch_tab:
        items = [{"exchange": row.exchange.value, "symbol": row.symbol, "name": row.description}
                 for row in watchlist.get_watchlist()]
        render_stock_rows(items[:8], by_key, stock_page, "home_watch")
    equity_quotes = [row for row in quotes if row["exchange"] == "NSE" and row["symbol"] in names]
    latest = max((row["date"] for row in equity_quotes), default=None)
    prior = latest - timedelta(days=1) if latest else None
    while prior and not NSEMarketCalendar.is_trading_session(prior):
        prior -= timedelta(days=1)
    comparable = [row for row in equity_quotes if row["date"] == latest and row["prior_date"] == prior]
    for tab, positive in ((gain_tab, True), (loss_tab, False)):
        with tab:
            if latest:
                st.caption(f"Cached NSE equities · {len(comparable)} comparable stocks · {latest:%d %b %Y}"
                           + (" · Stale snapshot" if latest < session else ""))
            ranked = sorted((row for row in comparable if (row["change"] > 0 if positive else row["change"] < 0)),
                            key=lambda row: row["change"], reverse=positive)
            items = [{**row, "name": names[row["symbol"]]} for row in ranked[:8]]
            render_stock_rows(items, by_key, stock_page, "gainers" if positive else "losers",
                              "No comparable stocks with this price movement are cached.")
