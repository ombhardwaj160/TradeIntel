"""A stock's prices, technical checks and measured five-session outlook."""

from datetime import timedelta
import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.schemas import Exchange
from src.dashboard.pages.stock_search import TICKER_PATTERN
from src.dashboard.components import render_stock_chart
from src.dashboard.market_workspace import completed_session, open_stock
from src.ml.features import extract_ml_features
from src.ml.forecast_targets import calculate_forward_returns
from src.ml.forecast_validation import validate_return_forecaster
from src.ml.forecasting import RidgeRegressionReturnModel

HORIZON = 5
MINIMUM_BARS = 300
LOG = logging.getLogger(__name__)


@st.cache_data(show_spinner=False, max_entries=100)
def evaluate(candles, instrument_id):
    features = extract_ml_features(candles)
    target = calculate_forward_returns(candles, horizons=[HORIZON])[f"fwd_ret_{HORIZON}d"]
    valid = np.isfinite(features).all(axis=1) & np.isfinite(target)
    x, y = features.loc[valid].to_numpy(), target.loc[valid].to_numpy()
    vol = features.loc[valid, "atr_14_pct"].to_numpy()
    report = validate_return_forecaster(
        x, y, candles.loc[valid, "timestamp"].astype(str).tolist(), vol=vol,
        horizon_bars=HORIZON, instrument_id=instrument_id,
    )
    qualified = (
        report.mean_mae < report.zero_baseline_mae
        and report.holdout_mae is not None
        and report.holdout_mae < report.holdout_baseline_mae
        and report.holdout_rmse < report.holdout_baseline_rmse
        and report.holdout_directional_accuracy_pct > report.holdout_majority_accuracy_pct
        and report.interval_reliability_status == "CALIBRATED"
        and 70 <= report.holdout_coverage_pct <= 90
        and np.isfinite(features.iloc[-1]).all()
    )
    if not qualified:
        return report, None
    model = RidgeRegressionReturnModel(l2_reg=1.0, coverage_level=0.8).fit(x, y, vol=vol)
    prediction = model.predict_with_interval(
        features.tail(1).to_numpy(), vol=features["atr_14_pct"].tail(1).to_numpy()
    )
    return report, tuple(float(part[0]) for part in prediction)


def render_forecast(candles, instrument, provenance, session, listing_date=""):
    from src.intelligence.service import latest_forward
    latest,shared=latest_forward(5)
    matching=latest[latest.instrument==instrument] if not latest.empty else pd.DataFrame()
    if len(matching):
        from src.intelligence.data import MarketArchive
        from src.intelligence.quality import reconciliation_status
        check=reconciliation_status(MarketArchive()).get(instrument,{})
        if check.get('status')=='CONFLICT':st.warning('Price providers disagree for this stock. New trade recommendations are blocked; review Intelligence → Data health.')
        row=matching.iloc[0];st.subheader('Shared-model research')
        a,b,c=st.columns(3);a.metric('Estimated 5-session change',f'{row.expected_close_return:+.2f}%' if row.direction_available else 'No stock-specific direction');b.metric('Main target before stop',f'{row.p_target:.1%}');c.metric('Decision','NO TRADE')
        st.caption('Shared LightGBM/XGBoost models · Target probability concerns a 2:1 volatility barrier, not simply a price rise. No untouched-forward trading qualification. Open Intelligence for the entry zone, stop, targets and uncertainty.')
    from src.dashboard.pages.stock_predictions import render_numerical_outlook
    return render_numerical_outlook(candles, instrument, provenance, session)


def render_equity_forecast(discovery, store, manifests, on_demand=None,
                           watchlist=None, recent=None, paper_page=None):
    requested = st.session_state.pop("stock_handoff", None)
    if requested is not None:
        st.query_params["stock"] = f"{requested[0]}:{requested[1]}"
    elif value := st.query_params.get("stock"):
        exchange, separator, symbol = value.partition(":")
        active = st.session_state.get("active_outlook_stock")
        if (separator and exchange in ("NSE", "BSE") and TICKER_PATTERN.fullmatch(symbol)
                and (active is None or active[:2] != (exchange, symbol))):
            names = {row["symbol"]: row["name"] for row in discovery.list_nse_equities()} if exchange == "NSE" else {}
            requested = (exchange, symbol, names.get(symbol, symbol))
    if requested:
        st.session_state.active_outlook_stock = requested
    exchange, symbol, name = st.session_state.get(
        "active_outlook_stock", ("NSE", "RELIANCE", "Reliance Industries Ltd")
    )
    if recent is not None and (requested or st.session_state.get("last_viewed_stock") != (exchange, symbol)):
        recent.record(exchange, symbol, name)
        st.session_state.last_viewed_stock = (exchange, symbol)
    catalog_item = next((item for item in discovery.list_nse_equities() if item["symbol"] == symbol), {}) if exchange == "NSE" else {}
    listing_date = catalog_item.get("listing_date", "")
    instrument = f"{exchange}:{symbol}"
    name_col, quote_col = st.columns([3, 2], vertical_alignment="center")
    name_col.subheader(name if name != symbol else symbol)
    name_col.caption(f"{exchange} · {symbol}" + (f" · Listed {listing_date}" if listing_date else ""))
    quote_slot = quote_col.empty()
    refresh_col, watch_col = st.columns(2)
    refresh = refresh_col.button("Refresh prices", key=f"refresh_{instrument}", width="stretch")
    if watchlist is not None:
        saved = any(row.symbol == symbol and row.exchange.value == exchange for row in watchlist.get_watchlist())
        if watch_col.button("Remove from watchlist" if saved else "Add to watchlist",
                            key=f"watch_{instrument}", width="stretch"):
            if saved:
                watchlist.remove_symbol(symbol, Exchange(exchange))
            else:
                watchlist.add_symbol(symbol, Exchange(exchange), description=name)
            st.rerun()

    session = completed_session()
    try:
        candles = store.load_candles(instrument, "1d", exchange)
        if not candles.empty:
            candles = candles.loc[candles["timestamp"].dt.date <= session]
        needs_data = len(candles) < MINIMUM_BARS or candles.iloc[-1]["timestamp"].date() < session
        if on_demand is not None and (refresh or (needs_data and (requested or "active_outlook_stock" not in st.session_state))):
            start = candles.iloc[0]["timestamp"].date() if len(candles) >= MINIMUM_BARS else session - timedelta(days=3 * 366)
            with st.spinner(f"Loading {symbol} prices…"):
                result = on_demand.get_or_fetch(
                    symbol, exchange=Exchange(exchange), start_date=start,
                    end_date=session, force_refresh=True, name=None if name == symbol else name,
                )
            if result["status"] == "DATA_UNAVAILABLE":
                st.warning("The price provider returned no new data. Try refreshing again later.")
            else:
                st.session_state.pop("equity_scan", None)
                candles = store.load_candles(instrument, "1d", exchange)
                if not candles.empty:
                    candles = candles.loc[candles["timestamp"].dt.date <= session]
                metadata = result.get("metadata")
                if name == symbol and metadata and metadata.name:
                    name = metadata.name
                    if recent is not None:
                        recent.record(exchange, symbol, name)
        st.session_state.active_outlook_stock = (exchange, symbol, name)
        provenance = manifests.list_manifests(instrument, "1d")
    except (ValueError, OSError, ConnectionError):
        LOG.exception("Could not load %s", instrument)
        st.warning("Price history could not be loaded. Refresh to retry.")
        return
    if candles.empty:
        st.info("No daily prices available for this ticker. Try its exact NSE or BSE symbol.")
        return

    latest = candles.iloc[-1]["timestamp"]
    last_close = float(candles.iloc[-1]["close"])
    change = last_close / candles.iloc[-2]["close"] - 1 if len(candles) > 1 else None
    quote_slot.metric("Last close", f"₹{last_close:,.2f}", f"{change:+.2%}" if change is not None else None)
    st.caption(f"As of {latest:%d %b %Y} IST · {'Stale prices' if latest.date() < session else 'Latest completed session'}")
    outlook = render_forecast(candles, instrument, provenance, session, listing_date)
    view = st.radio("Price view", ["Intraday · auto-refresh", "Daily history"], horizontal=True,
                    key=f"price_view_{instrument}")
    if view == "Intraday · auto-refresh":
        from src.dashboard.pages.live_chart import render_intraday_chart
        render_intraday_chart(symbol, exchange, last_close)
    else:
        period_col, type_col = st.columns(2)
        window = period_col.radio("Chart range", ["1M", "3M", "6M", "1Y", "MAX"], index=1,
                                  horizontal=True, key=f"range_{instrument}")
        kind = type_col.radio("Chart type", ["Line", "Candles"], horizontal=True, key=f"type_{instrument}")
        show_ma = st.checkbox("Show moving averages", value=True)
        fig = render_stock_chart(candles, symbol, window, show_ma, st.session_state.get("theme", "light"))
        if kind == "Line":
            trace = fig.data[0]
            fig.data = fig.data[1:]
            fig.add_trace(go.Scatter(x=trace.x, y=trace.close, name="Close", line=dict(color="#087f70", width=2)),
                          row=1, col=1)
        # Keep these two common averages easy to read. The full technical view remains in research.
        fig.data = tuple(trace for trace in fig.data if trace.name != "SMA 200")
        if show_ma and len(candles) < 50:
            fig.data = tuple(trace for trace in fig.data if trace.name not in ("SMA 20", "SMA 50"))
            displayed_dates = pd.DatetimeIndex(fig.data[0].x)
            for period, color in ((5, "#3b82f6"), (10, "#f59e0b")):
                values = candles.set_index("timestamp")["close"].rolling(period).mean().reindex(displayed_dates)
                if values.notna().any():
                    fig.add_trace(go.Scatter(x=displayed_dates, y=values, name=f"SMA {period}",
                                             line=dict(color=color, width=1.5)), row=1, col=1)
        fig.update_layout(height=390, showlegend=True, paper_bgcolor="rgba(0,0,0,0)",
                          legend=dict(orientation="h", y=1.15), uirevision=f"{instrument}_{window}_{kind}")
        levels = outlook.get("patterns", {})
        if levels.get("support") and st.checkbox("Show pattern support and resistance", value=True,
                                                 key=f"pattern_levels_{instrument}"):
            for value, label, color in ((levels["support"], "20-session support", "#087f70"),
                                         (levels["resistance"], "20-session resistance", "#d85a53")):
                fig.add_hline(y=value, line_dash="dot", line_color=color, annotation_text=label, row=1, col=1)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"price_{instrument}")
    
    with st.expander("Chart checks", expanded=True):
        short_history = len(candles) < 50
        first_period, second_period = (5, 10) if short_history else (20, 50)
        first_average = candles["close"].rolling(first_period).mean().iloc[-1]
        second_average = candles["close"].rolling(second_period).mean().iloc[-1]
        comparison_days = min(20, len(candles) - 1)
        st.caption(f"{len(candles)} completed daily prices available"
                   + (f" · Listed {listing_date}" if listing_date else ""))
        prior_volume = candles["volume"].iloc[-21:-1].mean()
        high20 = candles["high"].tail(20).max()
        low20 = candles["low"].tail(20).min()
        a, b, c = st.columns(3)
        a.metric(f"{first_period}-day average", f"₹{first_average:,.2f}" if pd.notna(first_average) else f"{len(candles)} / {first_period} sessions")
        b.metric(f"{second_period}-day average", f"₹{second_average:,.2f}" if pd.notna(second_average) else f"{len(candles)} / {second_period} sessions")
        c.metric(f"Volume vs previous {comparison_days} sessions",
                 f"{candles.iloc[-1]['volume'] / prior_volume:.2f}×" if prior_volume > 0 and comparison_days > 0 else "Unavailable")
        if pd.notna(second_average):
            st.write(f"Last close is {'above' if last_close > second_average else 'below'} its {second_period}-day average.")
        st.caption(f"Last {min(20, len(candles))} sessions · Low ₹{low20:,.2f} · High ₹{high20:,.2f}")

    from src.dashboard.pages.stock_predictions import render_time_machine
    render_time_machine(symbol, exchange, outlook, paper_page)
    if paper_page is not None and exchange == "NSE":
        from src.dashboard.pages.scanner import scan_equities, render_setup
        row = scan_equities([{"symbol": symbol, "name": name, "exchange": exchange,
                              "sector": "General", "is_fno": False}], store, pd.Timestamp.now(tz="Asia/Kolkata"))[0][0]
        with st.expander("Trading setup"):
            render_setup(row, paper_page)
