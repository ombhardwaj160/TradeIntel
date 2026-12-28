"""
Dedicated Trading Intelligence & Research Monitor Dashboard Page.
Provides consolidated monitoring for:
- Account overview and virtual equity mark-to-market
- Frozen ExpD strategy status & SHA-256 manifest verification
- Market conditions, 6-state regime classifier, and ExpD eligibility
- Open position risk, boundary proximity, and holding horizon limits
- Itemized statutory cost attribution and independent DP audit
- Separate Backtest / Walk-Forward / Holdout / Forward performance curves
- Benchmark comparison vs NIFTY 50 with exposure adjustment
- Strategy health diagnostic statuses and research milestone progress
- Persistent local alert center
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.analysis.forward_paper_trading import (
    ForwardPaperTradingEngine,
    FrozenStrategyVerifier,
    MANIFEST_PATH,
    DATA_CUTOFF_DATE,
)
from src.monitoring.market_monitor import MarketMonitor
from src.monitoring.position_monitor import PositionRiskMonitor
from src.monitoring.cost_monitor import CostMonitor
from src.monitoring.benchmark_monitor import BenchmarkMonitor
from src.monitoring.strategy_health import StrategyHealthMonitor
from src.monitoring.alert_engine import AlertEngine
from src.dashboard.components import render_metric_card


def render_trading_monitor_page():
    """Renders the comprehensive Trading Intelligence & Research Monitor dashboard."""
    st.markdown("### 🖥️ Trading Intelligence & Research Monitor")
    st.caption("Consolidated operational monitoring, diagnostic health checks, and forward paper-trading telemetry.")

    # Theme setup for Plotly figures
    is_dark = st.session_state.get("theme", "light").lower() == "dark"
    plot_bg = "#1e293b" if is_dark else "#ffffff"
    paper_bg = "#0f172a" if is_dark else "#f8fafc"
    text_c = "#f8fafc" if is_dark else "#0f172a"
    grid_c = "#334155" if is_dark else "#e2e8f0"

    # Initialize monitoring services
    market_mon = MarketMonitor()
    pos_mon = PositionRiskMonitor()
    cost_mon = CostMonitor()
    bench_mon = BenchmarkMonitor()
    health_mon = StrategyHealthMonitor()
    alert_eng = AlertEngine()

    # Load frozen manifest
    manifest_info = {}
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r") as f:
                manifest_info = json.load(f)
        except Exception:
            pass

    cfg_hash = manifest_info.get("configuration_hash", "UNKNOWN")[:12] + "..."
    manifest_ok, manifest_msg = FrozenStrategyVerifier.verify_manifest()

    # Fetch core data
    market_data = market_mon.get_market_overview()
    exposure_summary = pos_mon.get_portfolio_exposure_summary()
    cost_summary = cost_mon.get_cost_summary()
    health_summary = health_mon.evaluate_strategy_health()
    research_prog = health_mon.get_research_progress()

    # 1. System Posture & Strategy Status Top Bar
    st.markdown(
        f"""
        <div style="background: {'#1e293b' if is_dark else '#ffffff'}; border: 1px solid {'#334155' if is_dark else '#cbd5e1'}; border-radius: 8px; padding: 12px 18px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>
                <span style="font-size: 0.82rem; color: #64748b; font-weight: 600;">FROZEN STRATEGY</span><br>
                <strong style="color: {'#f8fafc' if is_dark else '#0f172a'}; font-size: 1.05rem;">ExpD_RegimeGated_ExpB</strong>
                <span style="background: #e2e8f0; color: #334155; font-size: 0.72rem; padding: 2px 6px; border-radius: 4px; font-weight: 600; margin-left: 6px;">v1.0.0-FROZEN</span>
            </div>
            <div>
                <span style="font-size: 0.82rem; color: #64748b; font-weight: 600;">MANIFEST INTEGRITY</span><br>
                <span style="color: {'#10b981' if manifest_ok else '#ef4444'}; font-weight: 700; font-size: 0.92rem;">
                    {'✓ SHA-256 Verified' if manifest_ok else '❌ Integrity Mismatch'}
                </span>
                <span style="color: #64748b; font-size: 0.75rem; margin-left: 4px;">({cfg_hash})</span>
            </div>
            <div>
                <span style="font-size: 0.82rem; color: #64748b; font-weight: 600;">DATA FRESHNESS & MODE</span><br>
                <span style="color: {'#f8fafc' if is_dark else '#0f172a'}; font-weight: 600; font-size: 0.92rem;">{market_data.get('data_mode', 'Historical EOD')}</span>
                <span style="color: #64748b; font-size: 0.75rem; display: block;">As of {market_data.get('freshness_timestamp', 'N/A')[:10]}</span>
            </div>
            <div>
                <span style="font-size: 0.82rem; color: #64748b; font-weight: 600;">DIAGNOSTIC STATUS</span><br>
                <span style="background: {'#10b98120' if health_summary['overall_health'] == 'HEALTHY' else '#f59e0b20'}; color: {'#10b981' if health_summary['overall_health'] == 'HEALTHY' else '#f59e0b'}; font-weight: 800; font-size: 0.88rem; padding: 3px 8px; border-radius: 6px;">
                    {health_summary['overall_health']}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Account & Virtual Portfolio Metrics
    st.markdown("#### 💼 Account & Virtual Equity Overview")
    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        render_metric_card("Virtual Capital", f"₹{exposure_summary['virtual_capital']:,.2f}", subtext="Initial starting equity")
    with a2:
        render_metric_card("Virtual Equity", f"₹{exposure_summary['current_virtual_equity']:,.2f}", subtext=f"Cash: ₹{exposure_summary['cash_balance']:,.2f}")
    with a3:
        render_metric_card("Invested Capital", f"₹{exposure_summary['invested_capital']:,.2f}", subtext=f"{exposure_summary['capital_utilization_pct']}% utilization")
    with a4:
        pnl_val = exposure_summary["total_net_pnl"]
        render_metric_card("Total Net P&L", f"₹{pnl_val:+,.2f}", subtext=f"Unrealized: ₹{exposure_summary['total_unrealized_pnl']:+,.2f}", change_pct=round((pnl_val / exposure_summary['virtual_capital']) * 100.0, 2))
    with a5:
        render_metric_card("Transaction Friction", f"₹{cost_summary['total_transaction_costs_inr']:,.2f}", subtext=f"{cost_summary['total_trades']} closed trades")

    st.markdown("---")

    # 3. Market Regime Monitor & Benchmark Cards
    st.markdown("#### 🌐 Market Regime & Benchmark Monitor")
    
    col_regime, col_indices = st.columns([1, 1])

    with col_regime:
        cur_regime = market_data.get("regime", "SIDEWAYS")
        is_eligible = market_data.get("expd_eligible", False)
        
        regime_color = "#10b981" if "BULLISH" in cur_regime else ("#ef4444" if "BEARISH" in cur_regime else "#f59e0b")
        elig_badge_color = "#10b981" if is_eligible else "#64748b"

        st.markdown(
            f"""
            <div style="background: {'#1e293b' if is_dark else '#ffffff'}; border: 1px solid {'#334155' if is_dark else '#cbd5e1'}; border-radius: 8px; padding: 16px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-weight: 700; font-size: 0.95rem; color: {'#f8fafc' if is_dark else '#0f172a'};">Current Macro Regime</span>
                    <span style="background: {regime_color}20; color: {regime_color}; font-weight: 800; font-size: 0.85rem; padding: 4px 10px; border-radius: 6px;">
                        {cur_regime}
                    </span>
                </div>
                <p style="font-size: 0.85rem; color: {'#cbd5e1' if is_dark else '#334155'}; line-height: 1.5; margin-bottom: 12px;">
                    {market_data.get('regime_explanation', '')}
                </p>
                <div style="border-top: 1px dashed {'#334155' if is_dark else '#e2e8f0'}; padding-top: 10px; display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 0.82rem; font-weight: 600; color: #64748b;">ExpD Strategy Eligibility:</span>
                    <span style="background: {elig_badge_color}20; color: {elig_badge_color}; font-weight: 700; font-size: 0.82rem; padding: 2px 8px; border-radius: 4px;">
                        {'ELIGIBLE (NEW ENTRIES PERMITTED)' if is_eligible else 'DISABLED (NO NEW ENTRIES)'}
                    </span>
                </div>
                <div style="font-size: 0.78rem; color: #64748b; margin-top: 4px;">
                    {market_data.get('eligibility_reason', '')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_indices:
        b1, b2 = st.columns(2)
        nifty_info = market_data.get("nifty", {})
        bank_info = market_data.get("banknifty", {})
        next_info = market_data.get("next50", {})
        vix_info = market_data.get("vix", {})

        with b1:
            st.metric("NIFTY 50", f"₹{nifty_info.get('close', 0.0):,.2f}", f"{nifty_info.get('change_pct', 0.0):+.2f}%")
            st.metric("NIFTY NEXT 50", f"₹{next_info.get('close', 0.0):,.2f}", f"{next_info.get('change_pct', 0.0):+.2f}%")
        with b2:
            st.metric("BANK NIFTY", f"₹{bank_info.get('close', 0.0):,.2f}", f"{bank_info.get('change_pct', 0.0):+.2f}%")
            st.metric("INDIA VIX", f"{vix_info.get('level', 15.0):.2f}", f"{vix_info.get('change', 0.0):+.2f}")

    st.markdown("---")

    # 4. Open Position Risk Monitor
    st.markdown("#### 🎯 Open Position Risk Monitor")
    open_positions = pos_mon.get_open_position_assessments()

    if open_positions:
        df_pos = pd.DataFrame(open_positions)
        cols_display = [
            "symbol", "entry_date", "entry_price", "current_price", "quantity",
            "unrealized_net_pnl_inr", "unrealized_net_pnl_pct", "stop_loss", "dist_to_stop_pct",
            "target", "dist_to_target_pct", "holding_days", "risk_status"
        ]
        st.dataframe(df_pos[cols_display], use_container_width=True, hide_index=True)
    else:
        st.info("No active virtual paper-trading positions. Capital is 100% in cash.")

    st.markdown("---")

    # 5. Signal Activity & Rejection Explanations
    st.markdown("#### 📡 Signal Activity & Rejection Explanations")
    journal_engine = ForwardPaperTradingEngine()
    signals_list = journal_engine.journal.get_all_signals()

    if signals_list:
        df_sig = pd.DataFrame(signals_list)
        f_stat = st.selectbox("Filter Signal Classification", ["ALL", "ENTRY_SIGNAL", "NO_TRADE", "REJECTED"], key="mon_sig_filter")
        if f_stat != "ALL":
            df_sig = df_sig[df_sig["status"] == f_stat]
        sig_cols = ["signal_date", "symbol", "regime", "score", "entry_price", "stop_loss", "target", "status", "rejection_reason"]
        st.dataframe(df_sig[[c for c in sig_cols if c in df_sig.columns]], use_container_width=True, hide_index=True)
    else:
        st.info("No signals logged yet. Run daily evaluation to evaluate candidates.")

    st.markdown("---")

    # 6. Detailed Telemetry Tabs: Costs, Benchmarks, Health, & Alerts
    tab_costs, tab_bench, tab_health, tab_prog, tab_alerts = st.tabs([
        "🧾 Transaction Cost Monitor",
        "📈 Benchmark Comparison",
        "🩺 Strategy Health Diagnostics",
        "🎯 Research Progress Tracker",
        "🔔 Local Alert Center",
    ])

    with tab_costs:
        st.markdown("##### Itemized Statutory Transaction Cost Breakdown")
        cost_audit_integrity = cost_mon.verify_cost_accounting_integrity()
        
        c_meta1, c_meta2 = st.columns([1, 1])
        with c_meta1:
            st.markdown(f"- **Total Fees Paid:** ₹{cost_summary['total_transaction_costs_inr']:,.2f}")
            st.markdown(f"- **Average Cost per Trade:** ₹{cost_summary['avg_cost_per_trade_inr']:,.2f}")
            st.markdown(f"- **Cost Drag on Turnover:** {cost_summary['cost_pct_of_turnover']}%")
            st.markdown(f"- **Statutory Model Parity:** {'✅ PASS' if cost_audit_integrity['statutory_parity_verified'] else '❌ FAIL'}")
            st.markdown(f"- **GST on DP Double-Count Check:** {'✅ CLEAN (NOT DOUBLE-COUNTED)' if not cost_audit_integrity['gst_double_counting_detected'] else '❌ DETECTED'}")
        
        with c_meta2:
            bd = cost_summary["breakdown"]
            fig_cost = go.Figure(data=[go.Pie(
                labels=list(bd.keys()),
                values=list(bd.values()),
                hole=0.45,
            )])
            fig_cost.update_layout(
                plot_bgcolor=plot_bg,
                paper_bgcolor=paper_bg,
                font=dict(color=text_c),
                height=250,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_cost, use_container_width=True)

        with st.expander("🔍 Independent Statutory Verification Findings"):
            for f in cost_audit_integrity.get("findings", []):
                st.markdown(f"- {f}")

    with tab_bench:
        st.markdown("##### Relative Performance vs NIFTY 50 Benchmark")
        bench_data = bench_mon.get_benchmark_comparison()

        if bench_data.get("trades_count", 0) == 0:
            st.warning("⚠️ **NO COMPLETED FORWARD TRADES — PERFORMANCE NOT YET EVALUABLE**")

        alpha_val = bench_data.get("relative_alpha_display") or (
            f"{bench_data['relative_alpha_pct']:+.2f}%" if bench_data.get("relative_alpha_pct") is not None else "N/A — NO STRATEGY EXPOSURE"
        )
        bench_bh_val = f"{bench_data['benchmark_nifty50']['buy_and_hold_return_pct']:+.2f}%"

        col_b_stat1, col_b_stat2, col_b_stat3 = st.columns(3)
        with col_b_stat1:
            render_metric_card("Strategy Raw Net Return", f"{bench_data['strategy']['raw_net_return_pct']:+.2f}%", subtext="Includes cash drag")
        with col_b_stat2:
            render_metric_card("NIFTY 50 Buy & Hold", bench_bh_val, subtext="100% fully invested")
        with col_b_stat3:
            render_metric_card("Selection Alpha", alpha_val, subtext=f"Avg Exposure: {bench_data['strategy']['avg_market_exposure_pct']}%")

        st.info(f"ℹ️ **Cash Exposure Context**: {bench_data.get('exposure_note', '')}")

    with tab_health:
        st.markdown("##### Strategy Health Invariants & Degradation Checks")
        h_col1, h_col2 = st.columns([1, 1])
        with h_col1:
            st.markdown(f"**Diagnostic Status:** `{health_summary['overall_health']}`")
            st.markdown(f"**Recommendation:** {health_summary['recommendation']}")
            st.markdown(f"**Summary:** {health_summary['summary']}")
        with h_col2:
            st.markdown("**Diagnostic Checks:**")
            for detail in health_summary.get("details", []):
                st.markdown(f"- {detail}")

    with tab_prog:
        st.markdown("##### Forward Validation Research Progress (Target: 100 Completed Trades)")
        prog_bar_val = research_prog["trade_progress_pct"] / 100.0
        st.progress(prog_bar_val, text=f"{research_prog['status_text']}")

        p1, p2, p3 = st.columns(3)
        ms = research_prog.get("milestones", {})
        with p1:
            m30 = ms.get("checkpoint_30d", {})
            st.markdown(f"**30-Day Checkpoint:** {'✅ ACHIEVED' if m30.get('achieved') else '⏳ PENDING'}")
            st.caption(m30.get("target", ""))
        with p2:
            m60 = ms.get("checkpoint_60d", {})
            st.markdown(f"**60-Day Checkpoint:** {'✅ ACHIEVED' if m60.get('achieved') else '⏳ PENDING'}")
            st.caption(m60.get("target", ""))
        with p3:
            m90 = ms.get("checkpoint_90d", {})
            st.markdown(f"**90-Day Checkpoint:** {'✅ ACHIEVED' if m90.get('achieved') else '⏳ PENDING'}")
            st.caption(m90.get("target", ""))

    with tab_alerts:
        st.markdown("##### Persistent Diagnostic Alerts")
        alerts_list = alert_eng.get_recent_alerts(limit=25)
        if alerts_list:
            df_al = pd.DataFrame(alerts_list)
            st.dataframe(df_al[["id", "category", "severity", "title", "message", "created_at"]], use_container_width=True, hide_index=True)
            if st.button("🗑️ Clear All Alerts"):
                alert_eng.clear_all_alerts()
                st.rerun()
        else:
            st.info("No active diagnostic alerts. All systems healthy.")


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Trading Monitor", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    render_trading_monitor_page()

