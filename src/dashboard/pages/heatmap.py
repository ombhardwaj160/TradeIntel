"""A searchable price heatmap with measured daily and intraday outlooks."""
from datetime import datetime, timedelta
import html
import math
import time
from urllib.parse import quote

import pandas as pd
import streamlit as st

from src.analysis.live_market import filter_catalog, breadth, session_open, build_intraday_outlook
from src.analysis.stock_outlook import build_outlook, entry_readiness, rounded_probabilities
from src.data.live_quotes import fetch_quote_batch
from src.dashboard.market_workspace import completed_session, open_stock
from src.dashboard.pages.stock_predictions import replay_history
from src.data.schemas import Exchange
from src.operations.calendar import IST


@st.cache_data(ttl=60, max_entries=30, show_spinner=False)
def live_quotes(symbols, refresh_slot):
    return fetch_quote_batch(symbols, datetime.now(IST))


@st.cache_data(max_entries=300, show_spinner=False)
def daily_estimate(symbol, session, signature, _store, _manifests):
    try:
        frame = _store.load_candles(f"NSE:{symbol}", "1d", "NSE")
        provenance = _manifests.list_manifests(f"NSE:{symbol}", "1d")
        return build_outlook(frame, horizon=5, as_of=session, verified=bool(provenance and not provenance[0].is_synthetic))
    except (ValueError, OSError, KeyError, ArithmeticError):
        return {"available": False, "validated": False, "reason": "Daily history could not be evaluated."}


def _signature(store, symbol):
    path = store.root_dir / "NSE/1d" / f"NSE_{symbol}.parquet"
    return (str(path), path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else (str(path), 0, 0)


def tile_colour(value, usable=True):
    if not usable or value is None:
        return "#eef1f3", "#586b77"
    strength = min(abs(value) / 3, 1)
    if abs(value) <= 0.05:
        return "#e8edee", "#425966"
    start, end = ((222, 246, 236), (26, 139, 101)) if value > 0 else ((255, 234, 229), (197, 65, 68))
    rgb = tuple(round(a + (b - a) * strength) for a, b in zip(start, end))
    return "#" + "".join(f"{part:02x}" for part in rgb), "#ffffff" if strength >= 0.65 else "#183d34" if value > 0 else "#662c2e"


def heatmap_html(items, quotes, forecasts, forecast_mode=False):
    tiles = []
    for item in items:
        symbol = item["symbol"]
        live = quotes[symbol]
        forecast = forecasts.get(symbol, {})
        value = forecast.get("estimate_pct") if forecast_mode else live.get("change_pct")
        usable = forecast.get("available") and not forecast.get("stale") if forecast_mode else live.get("current")
        background, foreground = tile_colour(value, usable)
        price = f"₹{live['price']:,.2f}" if live.get("price") is not None else "Price unavailable"
        move = f"{value:+.2f}%" if value is not None and usable else "Awaiting data"
        if forecast_mode:
            subline = ("Stale daily history · refresh" if forecast.get("stale") else
                       "5-session estimate · " + ("Checks passed" if forecast.get("validated") else "Research only"))
        elif forecast.get("available") and forecast.get("stale"):
            subline = "Daily history stale · refresh forecast"
        elif forecast.get("available"):
            subline = (f"5-session estimate {forecast['estimate_pct']:+.2f}% · P(up) {forecast['probabilities'][0]:.0%} · "
                       + ("Tested" if forecast.get("validated") else "Research"))
        else:
            subline = "Daily forecast needs history"
        stamp = pd.Timestamp(live["timestamp"]).strftime("%d %b %H:%M IST") if live.get("timestamp") else "No quote"
        title = html.escape(f"{item['name']} · {live['status']} · {stamp}", quote=True)
        tiles.append(f'<a class="hm-tile" href="/ai_analysis?stock={quote("NSE:" + symbol, safe="")}" '
                     f'title="{title}" style="background:{background};color:{foreground}">'
                     f'<strong>{html.escape(symbol)}</strong><span class="hm-price">{price}</span>'
                     f'<span class="hm-move">{move}</span><span class="hm-sub">{html.escape(subline)}</span>'
                     f'<span class="hm-stamp">{html.escape(live["status"])} · {stamp}</span></a>')
    return '''<style>
      .hm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin:12px 0 18px}
      .hm-tile{display:flex;flex-direction:column;gap:6px;min-height:162px;padding:16px;border-radius:14px;text-decoration:none!important;transition:transform .15s ease,box-shadow .15s ease}
      .hm-tile:hover{transform:translateY(-2px);box-shadow:0 6px 20px #17362b18}.hm-tile strong{font-size:15px;letter-spacing:.01em}
      .hm-price{font-size:14px}.hm-move{font-size:24px;font-weight:700;line-height:1.2}.hm-sub{font-size:11px;line-height:1.4}.hm-stamp{font-size:10px;margin-top:auto;opacity:.8}
      @media(max-width:600px){.hm-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.hm-tile{padding:12px;min-height:155px}}
      @media(prefers-reduced-motion:reduce){.hm-tile{transition:none}}
    </style><div class="hm-grid">''' + "".join(tiles) + "</div>"


def _render_intraday_prediction(result):
    if not result.get("available"):
        st.info("Intraday prediction unavailable · " + result.get("reason", "Load current market history."))
        return
    stale = (datetime.now(IST) - pd.Timestamp(result["data_timestamp"]) - timedelta(minutes=5)).total_seconds() > 7 * 60
    st.markdown(f"**{result['direction'].title()} bias · {result['estimate_pct']:+.2f}% estimated over the next {result['minutes']} minutes**")
    st.caption(f"Completed 5m candle {pd.Timestamp(result['data_timestamp']):%d %b %H:%M} IST · "
               f"Forecast endpoint {pd.Timestamp(result['endpoint']):%H:%M} IST · {result['past_sessions']} past complete sessions")
    a, b, c = st.columns(3)
    a.metric("Estimated price", f"₹{result['estimated_price']:,.2f}")
    b.metric("Estimated change per share", f"₹{result['expected_change_rupees']:+,.2f}")
    c.write(f"**Middle 80% range**  \n₹{result['reference_price'] * (1 + result['low_pct'] / 100):,.2f} to "
            f"₹{result['reference_price'] * (1 + result['high_pct'] / 100):,.2f}")
    for column, label, percent in zip(st.columns(3), ["Up >0.25%", "Down >0.25%", "Within ±0.25%"], rounded_probabilities(result["probabilities"])):
        column.metric(label, f"{percent}%")
    title, reason = entry_readiness(dict(result, stale=stale))
    st.info(f"**Enter now? {title}.** {reason}")
    metrics = result["validation"]
    with st.expander("Intraday accuracy and evidence"):
        if metrics["samples"]:
            st.write(f"{metrics['samples']} non-overlapping chronological test forecasts · "
                     f"Direction correct {metrics['direction_accuracy']:.0%}; comparison {metrics['baseline_accuracy']:.0%}. "
                     f"Average return error {metrics['mae']:.3f} pp; flat-price comparison {metrics['baseline_mae']:.3f} pp.")
            st.write(f"Probability error {metrics['brier']:.3f}; historical-frequency comparison {metrics['baseline_brier']:.3f}. "
                     f"80% range coverage {metrics['coverage']:.0%}.")
        st.caption("Analogs compare momentum, volatility, volume, candle shape and time of day. Each test uses earlier realised labels. "
                   "Labels never span an overnight break, missing candle or the 15:10 exit cutoff. Estimates are before charges.")


def render_heatmap(discovery, store, manifests, watchlist, detail_page, on_demand):
    st.title("Market heatmap")
    st.caption("Auto-refreshing NSE prices, market breadth and measured outlooks in one place.")
    catalog = discovery.list_nse_equities()
    cached = {path.stem.removeprefix("NSE_") for path in (store.root_dir / "NSE/1d").glob("*.parquet")}
    watch = {item.symbol for item in watchlist.get_watchlist() if item.exchange.value == "NSE"}
    first, second, third = st.columns([2, 2, 1])
    scope = first.selectbox("Stocks to display", ["Downloaded NSE stocks", "Watchlist", "All NSE equities"])
    query = second.text_input("Find any NSE stock", placeholder="Symbol or company name")
    size = third.selectbox("Tiles per page", [12, 24, 48])
    a, b, c = st.columns([2, 2, 1])
    sector = a.selectbox("Sector", ["All", *sorted({item.get("sector") or "Unclassified" for item in catalog})])
    fno = b.checkbox("F&O-eligible stocks only")
    auto = c.toggle("Auto-refresh", value=True)
    allowed = cached if scope == "Downloaded NSE stocks" else watch if scope == "Watchlist" else None
    if query.strip():
        allowed = None
        st.caption("Search covers the full supported NSE equity catalog. Sector and F&O filters still apply.")
    matches = filter_catalog(catalog, query, sector, fno, allowed)
    if not matches:
        st.info("No stocks match these filters. Search a symbol or choose All NSE equities.")
        return
    pages = math.ceil(len(matches) / size)
    page = st.number_input("Heatmap page", min_value=1, max_value=pages, step=1,
                           key=f"hm_page_{scope}_{query}_{sector}_{fno}_{size}")
    items = matches[(page - 1) * size:page * size]
    symbols = tuple(item["symbol"] for item in items)
    st.caption(f"{len(catalog):,} NSE equities searchable · Showing {(page - 1) * size + 1}–"
               f"{(page - 1) * size + len(items)} of {len(matches):,} matches · Live downloads cover this page.")
    mode = st.radio("Tile colours", ["Live price move", "Five-session forecast"], horizontal=True)
    show_forecasts = st.toggle("Show daily forecasts on tiles", value=True)
    interval = 60 if auto and session_open(datetime.now(IST)) else None

    @st.fragment(run_every=interval)
    def panel():
        now = datetime.now(IST)
        if bool(interval) != bool(auto and session_open(now)):
            st.rerun()
        if st.button("Refresh heatmap", key="hm_refresh"):
            st.session_state.hm_refresh_counter = st.session_state.get("hm_refresh_counter", 0) + 1
        if st.button("Refresh daily history for this page", key="hm_refresh_page_history"):
            failed = []
            progress = st.progress(0, text="Refreshing daily forecast history…")
            expected = completed_session(now)
            for index, symbol in enumerate(symbols):
                try:
                    existing = store.load_candles(f"NSE:{symbol}", "1d", "NSE")
                    recent = existing.loc[existing["timestamp"].dt.date <= expected] if not existing.empty else existing
                    needs_more = len(recent) < 300
                    stale = recent.empty or recent.iloc[-1]["timestamp"].date() < expected
                    if needs_more or stale:
                        start = expected - timedelta(days=3 * 366) if needs_more else recent.iloc[-1]["timestamp"].date() - timedelta(days=7)
                        result = on_demand.get_or_fetch(symbol, exchange=Exchange.NSE, start_date=start,
                            end_date=expected, force_refresh=True,
                            name=next(item["name"] for item in items if item["symbol"] == symbol))
                        if result["status"] == "DATA_UNAVAILABLE":
                            failed.append(symbol)
                except (ValueError, OSError, ConnectionError, RuntimeError):
                    failed.append(symbol)
                progress.progress((index + 1) / len(symbols), text=f"Checked {index + 1}/{len(symbols)} · {symbol}")
            progress.empty()
            if failed:
                st.warning("Daily history unavailable for: " + ", ".join(failed))
            else:
                st.success("Page history refreshed. Forecasts below use the latest available daily prices.")
        slot = str(int(time.time() // 60)) if auto and session_open(now) else now.date().isoformat()
        slot += f"_{st.session_state.get('hm_refresh_counter', 0)}"
        with st.spinner(f"Refreshing {len(symbols)} stock prices…"):
            quotes = live_quotes(symbols, slot)
        by_symbol = {row["symbol"]: row for row in quotes}
        forecasts = {}
        if show_forecasts or mode == "Five-session forecast":
            with st.spinner("Checking available daily forecasts…"):
                for symbol in symbols:
                    forecasts[symbol] = daily_estimate(symbol, completed_session(now), _signature(store, symbol), store, manifests)
        counts = breadth(quotes)
        for column, label, value in zip(st.columns(4), ["Comparable quotes", "Advancing", "Declining", "Flat"],
                                       [f"{counts['comparable']}/{len(symbols)}", counts["advances"], counts["declines"], counts["flat"]]):
            column.metric(label, value)
        st.caption(f"Checked {now:%H:%M:%S} IST · {counts['stale']} stale · {counts['missing']} missing · "
                   + ("Refreshes every 60 seconds while this session is open." if interval else "Automatic refresh paused outside market hours or by your setting."))
        st.caption("Yahoo Finance · Delay unverified · Price moves compare completed 5m candles with the previous session's last available candle. "
                   "Breadth covers the displayed page. Grey tiles flag unavailable or stale data.")
        st.markdown(heatmap_html(items, by_symbol, forecasts, mode == "Five-session forecast"), unsafe_allow_html=True)
        qualified = sum(bool(result.get("validated") and not result.get("stale")) for result in forecasts.values())
        available = sum(bool(result.get("available") and not result.get("stale")) for result in forecasts.values())
        if forecasts:
            st.caption(f"Current daily model coverage: {available}/{len(symbols)} · Passed historical checks: {qualified}. "
                       "Forecasts use completed daily closes; live colours describe observed price movement. "
                       "Forecast checks and entry triggers are separate. Click a tile for its full chart and entry rules.")
        selected = st.selectbox("Inspect a stock", symbols, key="hm_selected")
        selected_item = next(item for item in items if item["symbol"] == selected)
        left, right = st.columns(2)
        if left.button("Open chart, patterns and Time Machine", key="hm_open", width="stretch"):
            open_stock("NSE", selected, selected_item["name"], detail_page)
        if right.button("Download / refresh selected daily history", key="hm_history", width="stretch"):
            with st.spinner(f"Loading {selected} daily history…"):
                result = on_demand.get_or_fetch(selected, exchange=Exchange.NSE, start_date=completed_session(now) - timedelta(days=3 * 366),
                    end_date=completed_session(now), force_refresh=True, name=selected_item["name"])
            if result["status"] == "DATA_UNAVAILABLE":
                st.warning("The provider returned no daily history. Try again later.")
            else:
                st.success("Daily history updated. Refresh heatmap to include its forecast.")
        st.subheader("Selected stock · live intraday prediction")
        st.caption("Uses the latest completed 5-minute candle and up to 60 days of observed intraday history.")
        horizon = st.radio("Intraday prediction horizon", [3, 6, 12], format_func=lambda value: f"{value * 5} minutes", horizontal=True, key="hm_intraday_horizon")
        forecast_key = f"hm_intraday_{selected}_{horizon}"
        update = st.button("Update live prediction", type="primary", key="hm_live_prediction")
        prior_prediction = st.session_state.get(forecast_key, {})
        new_bar = (prior_prediction.get("available") and auto and session_open(now)
                   and now >= pd.Timestamp(prior_prediction["data_timestamp"]) + timedelta(minutes=10))
        if update or new_bar:
            try:
                with st.spinner(f"Checking {selected}'s intraday history and forecast tests…"):
                    data = replay_history(selected, now.strftime("%Y-%m-%d %H:%M"))
                    st.session_state[forecast_key] = build_intraday_outlook(data, datetime.now(IST), horizon, verified=True)
            except (ValueError, OSError, ConnectionError, RuntimeError):
                st.session_state[forecast_key] = {"available": False, "reason": "The intraday provider could not load enough usable history. Retry or open the daily chart."}
        if forecast_key in st.session_state:
            _render_intraday_prediction(st.session_state[forecast_key])
        else:
            st.info("Choose a horizon and Update live prediction to estimate the next move from current intraday data.")
        st.caption("After the first update, Auto-refresh checks for a newly closed five-minute candle and updates this forecast while the market is open.")
        with st.expander("Quote timestamps and downloadable snapshot"):
            rows = [{"Symbol": row["symbol"], "Price": row["price"], "Move %": row["change_pct"], "Data": row["status"],
                     "Candle": row["timestamp"], "Note": row["reason"],
                     "5-session estimate %": forecasts.get(row["symbol"], {}).get("estimate_pct"),
                     "Forecast passed tests": forecasts.get(row["symbol"], {}).get("validated", False)} for row in quotes]
            frame = pd.DataFrame(rows)
            st.dataframe(frame, hide_index=True, width="stretch")
            st.download_button("Download heatmap snapshot", frame.to_csv(index=False), file_name="TradeIntel-heatmap.csv", mime="text/csv")
    panel()
