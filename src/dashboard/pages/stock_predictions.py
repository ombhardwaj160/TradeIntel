"""Understandable numerical outlook and the NSE Day Trader Time Machine."""
from datetime import datetime, timedelta
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis.stock_outlook import build_outlook, entry_readiness, rounded_probabilities
from src.analysis.trader_replay import run_time_machine
from src.data.providers.base import FetchRequest
from src.data.schemas import Exchange, AssetClass, Timeframe
from src.operations.calendar import IST, NSEMarketCalendar

SKILL_URL = "https://github.com/ankurgoels/trader-skills-india"


@st.cache_data(show_spinner=False, max_entries=120)
def measured_outlook(candles, horizon, session, verified):
    return build_outlook(candles, horizon, session, verified)


def _endpoint_day(timestamp, horizon):
    day, count = pd.Timestamp(timestamp).date(), 0
    while count < horizon:
        day += timedelta(days=1)
        count += int(NSEMarketCalendar.is_trading_session(day))
    return day


def render_numerical_outlook(candles, instrument, provenance, session):
    st.subheader("Price prediction")
    horizon = st.radio("Prediction horizon", [1, 5, 20], index=1,
                       format_func=lambda value: f"{value} trading session{'s' if value > 1 else ''}",
                       horizontal=True, key=f"prediction_horizon_{instrument}")
    verified = bool(provenance and not provenance[0].is_synthetic)
    with st.spinner("Measuring historical chart analogs…"):
        result = measured_outlook(candles, horizon, session, verified)
    if not result["available"]:
        st.info("Prediction unavailable · " + result["reason"])
        st.caption("No invented direction or probability is filled in when history is missing.")
        return result
    price = result["reference_price"]
    estimate = result["estimate_pct"]
    direction = {"UP": "Upward bias", "DOWN": "Downward bias", "SIDEWAYS": "Sideways / uncertain"}[result["direction"]]
    end = _endpoint_day(result["data_timestamp"], horizon)
    with st.container(border=True):
        st.markdown(f"### {direction} · {estimate:+.2f}% estimated")
        st.caption(f"{horizon} trading-session endpoint · {end:%d %b %Y} · "
                   f"Based on the {pd.Timestamp(result['data_timestamp']):%d %b %Y} daily close · "
                   f"{'Stale prices' if result['stale'] else 'Latest completed daily session'}")
        a, b, c = st.columns(3)
        a.metric("Central price estimate", f"₹{result['estimated_price']:,.2f}")
        b.metric("Estimated change per share", f"₹{result['expected_change_rupees']:+,.2f}", f"{estimate:+.2f}%")
        c.markdown("**Possible price range · middle 80%**")
        c.write(f"₹{price * (1 + result['low_pct'] / 100):,.2f} to ₹{price * (1 + result['high_pct'] / 100):,.2f}")
        for column, label, probability in zip(st.columns(3),
                ["Up more than 0.25%", "Down more than 0.25%", "Within ±0.25%"], rounded_probabilities(result["probabilities"])):
            column.metric(label, f"{probability}%")
        st.caption(f"Estimated odds from {result['sample_count']} non-overlapping historical analogs. "
                   "The rupee estimate is a model output, not a known future price.")
        st.caption("Daily-close model: today's intraday moves are not inputs. The Time Machine below tests an observed intraday plan.")
        title, reason = entry_readiness(result)
        st.info(f"**Enter now? {title}.** {reason}")

    with st.expander("Chart patterns and prediction accuracy"):
        patterns = result["patterns"]
        if patterns["matches"]:
            st.dataframe(pd.DataFrame(patterns["matches"])[["pattern", "bias"]].rename(
                columns={"pattern": "Pattern detected", "bias": "Interpretation"}), hide_index=True, width="stretch")
        else:
            st.write("No named pattern matched the current completed daily candles.")
        st.write(f"Prior 20-session support ₹{patterns['support']:,.2f} · Resistance ₹{patterns['resistance']:,.2f}")
        st.caption("The NSE Day Trader scanner checks breakouts, flags, average reclaims and oversold bounces. "
                   "Bearish rules and engulfing candles are also checked. The probability model compares trend, "
                   "momentum, volatility, volume and candle shape; pattern names do not come with invented win rates.")
        metrics = result["validation"]
        st.markdown("**Historical test: " + ("passed the comparison checks**" if result["validated"] else "no demonstrated forecasting edge**"))
        if metrics["samples"]:
            a, b, c = st.columns(3)
            a.metric("Correct direction", f"{metrics['direction_accuracy']:.0%}")
            b.metric("Simple direction baseline", f"{metrics['baseline_accuracy']:.0%}")
            c.metric("Test forecasts", metrics["samples"])
            st.write(f"Average price-move error: {metrics['mae']:.2f} percentage points; "
                     f"flat-price comparison: {metrics['baseline_mae']:.2f} pp. "
                     f"Probability error (Brier, lower is better): {metrics['brier']:.3f}; "
                     f"historical-frequency comparison: {metrics['baseline_brier']:.3f}.")
            st.write(f"The proposed 80% range covered {metrics['coverage']:.0%} of historical test outcomes.")
            observations = pd.DataFrame(result["validation_predictions"])
            fig = go.Figure()
            for key, label, color in [("actual", "Actual move", "#6d67be"), ("predicted", "Estimated move", "#087f70")]:
                fig.add_trace(go.Scatter(x=observations["date"], y=observations[key], name=label,
                                         line=dict(color=color, width=1.6)))
            fig.add_hline(y=0, line_dash="dot", line_color="#9ba4ae")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="Return (%)",
                              legend=dict(orientation="h", y=1.2), template="plotly_white")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"analog_accuracy_{instrument}")
        st.caption("Fixed model settings. Historical tests advance in time with non-overlapping outcomes; each "
                   "prediction uses only labels already known at that close. Passing needs at least 30 tests, "
                   "lower price and probability errors than the baselines, higher direction accuracy and 70–90% range coverage.")
        up_low, up_high = result["up_interval"]
        down_low, down_high = result["down_interval"]
        st.caption(f"95% sampling interval: upside frequency {up_low:.0%}–{up_high:.0%}; "
                   f"downside {down_low:.0%}–{down_high:.0%}. These describe sample uncertainty; "
                   "market changes can add further error. All daily forecasts are before charges.")
        st.caption("[NSE Day Trader skill source](" + SKILL_URL + ") · Chart analog model v1")
    return result


@st.cache_data(ttl=300, max_entries=20, show_spinner=False)
def replay_history(symbol, refresh_key):
    from src.dashboard.pages.live_chart import intraday_provider
    now = datetime.now(IST)
    data = intraday_provider().fetch_ohlcv(FetchRequest(symbol=symbol, exchange=Exchange.NSE,
        asset_class=AssetClass.EQUITY, timeframe=Timeframe.M5,
        start_date=now.date() - timedelta(days=59), end_date=now.date()), max_retries=1)
    if data.is_synthetic:
        raise ValueError("Time Machine requires observed market candles.")
    return data.df


def render_time_machine(symbol, exchange, outlook, paper_page=None):
    with st.expander("Time Machine · replay the trade before risking money"):
        st.write("10,000 replays from this stock's past five-minute candles. "
                 "Simulation odds are separate from the daily forecast above.")
        if exchange != "NSE":
            st.info("This skill adapter supports NSE equities. BSE daily predictions and charts remain available.")
            return
        source = st.radio("Plan to test", ["Latest completed price · hypothetical plan", "Opening-range breakout · original trigger"],
                          key=f"tm_source_{symbol}")
        kind = "orb" if source.startswith("Opening") else "latest"
        st.caption("The latest-price scenario assumes a 1% stop and 2R target. These are test levels, not predicted prices. "
                   "The opening-range plan uses its midpoint stop and 2R target. Both end at 15:10 IST.")
        key = f"time_machine_{symbol}_{kind}"
        if st.button("Run Time Machine", key=f"run_tm_{symbol}", type="primary"):
            try:
                with st.spinner("Downloading up to 60 days and replaying 10,000 paths…"):
                    history = replay_history(symbol, datetime.now(IST).strftime("%Y-%m-%d %H:%M"))
                    st.session_state[key] = run_time_machine(history, symbol, datetime.now(IST), source=kind)
            except (ValueError, OSError, RuntimeError, ConnectionError) as error:
                st.session_state.pop(key, None)
                st.warning("Time Machine unavailable · " + str(error))
        result = st.session_state.get(key)
        if not result:
            st.caption("Requires at least 20 complete past sessions plus a current, completed five-minute entry candle. "
                       "Missing bars are excluded; the current session never enters the replay pool.")
            return
        mc, plan, history = result["mc"], result["plan"], result["history"]
        st.caption(f"5-minute bars · Data {pd.Timestamp(result['data_timestamp']):%d %b %Y %H:%M} IST · "
                   f"Run {result['created_at']} · {mc['pool_sessions']} past sessions · Seed {mc['seed']}")
        age = datetime.now(IST) - pd.Timestamp(result["data_timestamp"])
        if age.total_seconds() > 12 * 60:
            st.warning("Saved simulation uses stale entry data. Run it again before assessing a new plan.")
        if result["observed_outcome"]:
            st.warning("Historical entry · " + result["observed_outcome"] + " The simulation below starts at that old entry time.")
        elif result["historical_entry"]:
            st.warning("The opening-range trigger is more than one bar old. This is an entry-time replay, not a fresh entry.")
        st.write(f"Scenario entry ₹{plan['entry']:,.2f} · Stop ₹{plan['stop']:,.2f} · "
                 f"Target ₹{plan['target']:,.2f} · Reward:risk {plan['target_r']:.2f}:1")
        for column, label, value in zip(st.columns(4), ["Target first", "Stop first", "Neither by 15:10", "Positive trade · before costs"],
                                       [mc["p_target"], mc["p_stop"], mc["p_neither"], mc["p_green"]]):
            column.metric(label, f"{value:.1%}")
        st.write(f"Median end price ₹{mc['median_close']:,.2f}; simulated 5th–95th percentile "
                 f"₹{mc['p5_close']:,.2f}–₹{mc['p95_close']:,.2f}. "
                 f"Average result {mc['avg_R']:+.3f}R before charges and gap slippage.")
        st.markdown("**" + result["verdict"] + "**")
        for note in result["verdict_notes"]:
            st.write(note)
        if history.get("rule"):
            st.write(f"Actual historical rule checks: {history['triggered']} triggers in {history['sessions']} sessions; "
                     f"{history['target']} target first, {history['stop']} stop first, {history['close']} neither. "
                     + (f"Average {history['avg_R']:+.3f}R before charges." if history['avg_R'] is not None else ""))
        else:
            st.caption("No same-rule historical win rate is reported for a hypothetical latest-price entry. "
                       "Opening-range mode includes the actual rule replay.")
        bands = np.array(mc["bands"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mc["band_times"], y=bands[:, 4], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=mc["band_times"], y=bands[:, 0], fill="tonexty", fillcolor="rgba(8,127,112,0.12)",
                                 line=dict(width=0), name="90% simulated price band"))
        fig.add_trace(go.Scatter(x=mc["band_times"], y=bands[:, 2], line=dict(color="#087f70"), name="Simulated median"))
        fig.add_hline(y=plan["stop"], line_dash="dot", line_color="#d85a53", annotation_text="Stop")
        fig.add_hline(y=plan["target"], line_dash="dot", line_color="#087f70", annotation_text="Target")
        fig.update_layout(height=290, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="Scenario price (₹)",
                          xaxis_title="Bar close time (IST)", legend=dict(orientation="h", y=1.18), template="plotly_white")
        st.plotly_chart(fig, width="stretch", key=f"tm_chart_{symbol}_{kind}")
        st.caption("Simulated price paths continue after a stop or target to show the underlying price distribution. "
                   "Trade outcome odds stop at the first touch; both touched in one bar counts as stop first.")
        title, reason = entry_readiness(outlook)
        st.info(f"**Enter now? {title}.** {reason} A favourable replay alone does not override the forecast checks.")
        st.download_button("Download replay results", json.dumps(result, indent=2),
                           file_name=f"{symbol}-time-machine.json", mime="application/json", key=f"tm_download_{symbol}")
        if paper_page is not None and st.button("Load these scenario levels in Paper Trading", key=f"tm_paper_{symbol}"):
            st.session_state.paper_draft = {"symbol": symbol, "entry": plan["entry"], "stop": plan["stop"],
                "target": plan["target"], "trigger": plan["entry"], "timestamp": result["data_timestamp"]}
            st.switch_page(paper_page)
        st.caption("[trader-in-timemachine skill](" + SKILL_URL + "/tree/main/trader-in-timemachine) · "
                   "Built from the stock's last 60 days; simulation odds are not forecasts or promises.")
