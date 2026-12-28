"""
Dedicated Forward Paper Trading and Strategy Evaluation Terminal (Phase 12H / 12H.1).
Visualizes out-of-sample forward paper trading for the frozen ExpD strategy.
Displays checkpoint progress (A: 30, B: 60, C: 100), objective research verdict,
daily exposure-adjusted benchmark alpha, regime performance, concentration risk,
and statistical confidence intervals with strict zero-sample auditing.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
import json
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.analysis.forward_paper_trading import (
    ForwardPaperTradingEngine,
    FrozenStrategyVerifier,
    DATA_CUTOFF_DATE,
    MANIFEST_PATH,
)
from src.evaluation import ForwardStrategyEvaluator
from src.dashboard.components import render_metric_card
from src.dashboard.market_workspace import completed_session
from src.operations.calendar import IST


def render_forward_paper_trading_page():
    """Renders the comprehensive Forward Paper Trading & Evaluation Terminal."""
    st.markdown("### 📋 Forward Paper-Trading & Performance Evaluation")
    st.caption("Automated paper-strategy testing. Run a completed trading session to generate signals. "
               "Open Paper Trading to view your manually placed simulated orders.")

    # 1. Prominent Warning & Operational Disclosure
    st.warning(
        "⚠️ **EXPERIMENTAL PAPER-TRADING RESEARCH — STRICTLY SIMULATION MODE**\n\n"
        "This terminal runs exclusively in local-first research simulation mode. Zero live broker execution. "
        "All calculations incorporate adverse fills, exchange turnover fees, STT, DP charges, and slippage.",
        icon="🛡️"
    )

    evaluator = ForwardStrategyEvaluator()
    eval_res = evaluator.run_full_evaluation()

    engine = ForwardPaperTradingEngine()
    journal = engine.journal
    account = eval_res.get("account_state", journal.get_account_state())
    trade_counts = eval_res.get("trade_counts", {"completed": 0, "open": 0, "signals": 0, "target_trades": 100})
    metrics = eval_res.get("metrics", {})
    fmt = metrics.get("formatted_displays", {})
    returns_data = metrics.get("returns", {})
    trade_stats = metrics.get("trade_statistics", {})
    risk_data = metrics.get("risk", {})
    costs_data = metrics.get("costs", {})
    bench_data = eval_res.get("benchmark", {})
    regimes_data = eval_res.get("regimes", {})
    conc_data = eval_res.get("concentration", {})
    stats_data = eval_res.get("statistics", {})
    verdict_data = eval_res.get("verdict", {})

    open_trades = journal.get_open_trades()
    completed_trades = journal.get_completed_trades()
    all_signals = journal.get_all_signals()

    # 2. Strict Zero-Sample Warning Banner (Phase 12H.1 Task 4)
    if trade_counts["completed"] == 0:
        st.warning(
            "⚠️ **NO COMPLETED FORWARD TRADES — PERFORMANCE NOT YET EVALUABLE**\n\n"
            "No trades have closed in this forward-testing journal since the 2026-10-31 cutoff. "
            "Statistical metrics (win rate, profit factor, net return, confidence intervals) remain N/A "
            "until completed forward trades are executed and recorded.",
            icon="ℹ️"
        )

    # 3. Strategy Posture & Manifest Status Banner
    status_col1, status_col2, status_col3, status_col4 = st.columns(4)
    with status_col1:
        st.markdown("**Strategy:** `ExpD_RegimeGated_ExpB`")
        st.caption("Version: `1.0.0-FROZEN`")
    with status_col2:
        man_ok = eval_res.get("strategy", {}).get("manifest_status") == "VERIFIED MATCH"
        st.markdown(f"**Manifest Status:** {'✅ Verified Intact' if man_ok else '❌ Manifest Mismatch'}")
        st.caption("SHA-256 fingerprint verified" if man_ok else "Verification details are available in the evaluation protocol")
    with status_col3:
        st.markdown(f"**Data Cutoff:** `{DATA_CUTOFF_DATE}`")
        st.caption("Strict forward-only data boundary")
    with status_col4:
        st.markdown(f"**Current Checkpoint:** `{verdict_data.get('checkpoint', 'PRE_CHECKPOINT_A')}`")
        st.caption(f"{trade_counts['completed']} / {trade_counts['target_trades']} trades")

    # 4. Formal Research Verdict Banner
    v_badge = verdict_data.get("verdict_badge", "⏳ EVALUATION INSUFFICIENT")
    v_rationale = verdict_data.get("rationale", "")
    v_recom = verdict_data.get("recommendation", "")

    st.info(
        f"**Official Research Verdict:** {v_badge}\n\n"
        f"**Rationale:** {v_rationale}\n\n"
        f"**Recommendation:** {v_recom}"
    )

    st.markdown("---")

    # 5. Milestone Checkpoint Progress
    st.markdown("#### 🎯 Checkpoint Progress Toward 100 Forward Trades")
    c_col1, c_col2 = st.columns([3, 1])
    with c_col1:
        prog_frac = min(1.0, max(0.0, trade_counts["completed"] / 100.0))
        st.progress(prog_frac, text=f"Progress: {trade_counts['completed']} / 100 Completed Trades ({prog_frac * 100:.1f}%)")
    with c_col2:
        st.markdown(f"**Milestone Goal:** Checkpoint A (30 trades)")
        st.caption(f"Remaining for Checkpoint A: {max(0, 30 - trade_counts['completed'])} trades")

    # Checkpoint milestone indicators
    cp_a, cp_b, cp_c = st.columns(3)
    with cp_a:
        st.markdown(f"**Checkpoint A (30 Trades):** {'✅ COMPLETED' if trade_counts['completed'] >= 30 else '⏳ IN PROGRESS'}")
        st.caption("Sanity check, execution quality, fee drag")
    with cp_b:
        st.markdown(f"**Checkpoint B (60 Trades):** {'✅ COMPLETED' if trade_counts['completed'] >= 60 else '⏳ PENDING'}")
        st.caption("Consistency, regime breakdown, concentration")
    with cp_c:
        st.markdown(f"**Checkpoint C (100 Trades):** {'✅ COMPLETED' if trade_counts['completed'] >= 100 else '⏳ PENDING'}")
        st.caption("Comprehensive statistical forward assessment")

    st.markdown("---")

    # 6. Core Performance Metrics Cards (Task 1 Audit: Zero-sample N/A handling)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_metric_card("Virtual Capital", f"₹{account['virtual_capital']:,.2f}", subtext=f"Cash: ₹{account['cash_balance']:,.2f}")
    with m2:
        render_metric_card("Realized Net P&L", fmt.get("realized_net_pnl", "₹0.00"), subtext=f"Gross: {fmt.get('realized_gross_pnl', '₹0.00')}")
    with m3:
        render_metric_card("Win Rate", fmt.get("win_rate", "N/A — NO COMPLETED TRADES"), subtext=f"{trade_counts['completed']} closed trades")
    with m4:
        render_metric_card("Profit Factor", fmt.get("profit_factor", "N/A — NO COMPLETED TRADES"), subtext=f"Max DD: {fmt.get('max_drawdown', '0.00%')}")
    with m5:
        render_metric_card("Avg Net Return", fmt.get("avg_net_return", "N/A — NO COMPLETED TRADES"), subtext=f"Friction Paid: {fmt.get('total_costs', '₹0.00')}")

    st.markdown("---")

    # 7. Active Virtual Positions Section
    st.markdown("#### 🎯 Active Virtual Positions (Max 5 Concurrent)")
    if open_trades:
        df_open = pd.DataFrame(open_trades)
        display_cols = ["trade_id", "symbol", "direction", "entry_date", "entry_price", "quantity", "stop_loss", "target", "status"]
        st.dataframe(df_open[[c for c in display_cols if c in df_open.columns]], use_container_width=True, hide_index=True)
    else:
        st.info("No open virtual positions at this time. Capital is 100% in cash.")

    st.markdown("---")

    # 8. Daily Forward Operations Panel (Phase 12I)
    from src.operations.calendar import NSEMarketCalendar
    from src.operations.workflow import DailyForwardOperationsWorkflow

    st.markdown("#### ⚡ Daily Operations & Forward Ingestion Panel")
    workflow = DailyForwardOperationsWorkflow()
    today_dt = datetime.now(IST)
    today_str = today_dt.strftime("%Y-%m-%d")
    today_session_desc = NSEMarketCalendar.get_session_description(today_str)

    # Operational status cards
    op_c1, op_c2, op_c3, op_c4 = st.columns(4)
    with op_c1:
        st.markdown(f"**Today's NSE Status:**")
        st.caption(today_session_desc)
    with op_c2:
        latest_d = eval_res.get("data_validation", {}).get("latest_market_data_timestamp", "N/A")[:10]
        st.markdown(f"**Latest Store Ingestion:**")
        st.caption(f"{latest_d} (Historical EOD)")
    with op_c3:
        st.markdown(f"**Active Positions:**")
        st.caption(f"{len(open_trades)} / 5 concurrent")
    with op_c4:
        st.markdown(f"**Completed Trades:**")
        st.caption(f"{trade_counts['completed']} / {trade_counts['target_trades']} trades")

    eval_col1, eval_col2 = st.columns([2, 2])
    with eval_col1:
        eval_date = st.date_input("Target Trading Session for Daily Workflow", value=completed_session(), max_value=completed_session())
        st.caption("Validates market session, verifies frozen manifest, checks data quality, and simulates paper execution.")
    with eval_col2:
        st.caption("Downloads missing daily prices, checks all strategy instruments, and records simulated signals.")
        if st.button("Download data and run daily analysis", type="primary", width="stretch"):
            with st.spinner("Checking and downloading required market history…"):
                prepared = workflow.prepare_market_data(str(eval_date))
            if prepared["status"] == "READY":
                with st.spinner("Running the paper strategy…"):
                    result = workflow.execute_daily_operations(str(eval_date))
                result["data_downloaded"] = prepared["downloaded"]
                st.session_state.forward_operation_result = result
                st.rerun()
            else:
                st.session_state.forward_operation_result = {
                    **prepared, "target_date": str(eval_date),
                }
        operation = st.session_state.get("forward_operation_result")
        if operation:
            status = operation["status"]
            st.caption(f"Session · {operation['target_date']}")
            if status.startswith("SUCCESS"):
                st.success(f"Analysis completed. Opened {operation['trades_opened']} and closed "
                           f"{operation['trades_closed']} simulated trades.")
                if operation["trades_opened"] == 0:
                    st.caption("No new entries met the strategy rules for this session.")
            elif status in ("MARKET_CLOSED", "WAITING_FOR_FRESH_DATA"):
                st.info(operation["message"])
            else:
                st.warning(operation.get("message", "Analysis could not complete."))
            if operation.get("failures"):
                st.dataframe(pd.DataFrame(operation["failures"]), hide_index=True, width="stretch")


    st.markdown("---")

    # 9. Immutable Journal & Research Tabs
    (
        tab_trades,
        tab_signals,
        tab_bench,
        tab_regimes,
        tab_concentration,
        tab_stats,
        tab_costs,
        tab_method,
    ) = st.tabs([
        "📜 Closed Trade Journal",
        "📡 Generated Signals Log",
        "⚖️ Benchmark & Cash Drag",
        "🌐 Regime Performance",
        "🏢 Sector & Stock Concentration",
        "🔬 Statistical Uncertainty & CIs",
        "🧾 Itemized Statutory Costs",
        "📖 Evaluation Protocol & Rules",
    ])

    with tab_trades:
        st.markdown("##### Completed Forward Paper Trades")
        if completed_trades:
            df_comp = pd.DataFrame(completed_trades)
            sym_filter = st.selectbox("Filter by Symbol", ["ALL"] + sorted(list(df_comp["symbol"].unique())))
            if sym_filter != "ALL":
                df_comp = df_comp[df_comp["symbol"] == sym_filter]

            cols_show = [
                "trade_id", "symbol", "entry_date", "exit_date", "entry_price",
                "exit_price", "quantity", "gross_pnl", "total_costs", "net_pnl",
                "exit_reason", "holding_period_days", "mae_pct", "mfe_pct"
            ]
            st.dataframe(df_comp[[c for c in cols_show if c in df_comp.columns]], use_container_width=True, hide_index=True)
        else:
            st.info("No completed forward trades recorded yet. Run forward evaluations once fresh market data is ingested.")

    with tab_signals:
        st.markdown("##### Forward Signals History (Including Rejected / No Trade)")
        if all_signals:
            df_sig = pd.DataFrame(all_signals)
            status_filter = st.selectbox("Filter by Signal Status", ["ALL"] + list(df_sig["status"].unique()))
            if status_filter != "ALL":
                df_sig = df_sig[df_sig["status"] == status_filter]
            cols_sig = ["id", "signal_date", "symbol", "regime", "score", "rsi_14", "vol_ratio_20d", "entry_price", "stop_loss", "target", "status", "rejection_reason"]
            st.dataframe(df_sig[[c for c in cols_sig if c in df_sig.columns]], use_container_width=True, hide_index=True)
        else:
            st.info("No forward signals logged yet.")

    with tab_bench:
        st.markdown("##### Daily Exposure-Adjusted Benchmark Comparison vs NIFTY 50")
        b1, b2, b3 = st.columns(3)
        with b1:
            render_metric_card("Strategy Net Return", bench_data.get("strategy_net_return_display", "0.00%"), subtext="Includes cash drag")
        with b2:
            render_metric_card("NIFTY 50 Buy & Hold", bench_data.get("nifty50_buy_and_hold_return_display", "N/A — BENCHMARK DATA UNAVAILABLE"), subtext="100% fully invested")
        with b3:
            render_metric_card("Selection Alpha", bench_data.get("selection_alpha_display", "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"), subtext=f"Cash Drag: {bench_data.get('cash_drag_display', 'N/A')}")

        st.markdown("###### Explanation of Performance Attribution:")
        explanations = bench_data.get("methodology_explanation", {})
        st.markdown(f"- **Raw Strategy Return:** {explanations.get('raw_strategy_return', '')}")
        st.markdown(f"- **Exposure-Adjusted Benchmark Return:** {explanations.get('exposure_adjusted_benchmark', '')}")
        st.markdown(f"- **Cash Drag:** {explanations.get('cash_drag', '')}")
        st.markdown(f"- **Selection Alpha:** {explanations.get('selection_alpha', '')}")

        if bench_data.get("missing_dates_note"):
            st.info(f"ℹ️ **Benchmark Status Note:** {bench_data['missing_dates_note']}")

    with tab_regimes:
        st.markdown("##### Performance Breakdown across 6 Canonical Regimes")
        reg_breakdown = regimes_data.get("regime_breakdown", {})
        if reg_breakdown:
            df_reg = pd.DataFrame.from_dict(reg_breakdown, orient="index")
            df_reg.index.name = "Regime"
            st.dataframe(df_reg.reset_index(), use_container_width=True, hide_index=True)

        st.markdown(f"**Robustness Assessment:** `{regimes_data.get('robustness_verdict', 'INSUFFICIENT REGIME COVERAGE')}`")
        st.caption(regimes_data.get("robustness_note", ""))
        unobs = regimes_data.get("unobserved_regimes", [])
        if unobs:
            st.warning(f"Unobserved Regimes ({len(unobs)}): {', '.join(unobs)}")

    with tab_concentration:
        st.markdown("##### Sector and Individual Stock Concentration Analysis")
        st.markdown(f"**Dependence Assessment:** {conc_data.get('dependence_assessment', '')}")
        st.markdown(f"**Sample Integrity Check:** `{conc_data.get('retrospective_removal_check', 'PASS')}`")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("###### Stock Breakdown")
            st_b = conc_data.get("stock_breakdown", {})
            if st_b:
                df_st = pd.DataFrame.from_dict(st_b, orient="index")
                df_st.index.name = "Symbol"
                st.dataframe(df_st.reset_index(), use_container_width=True, hide_index=True)
            else:
                st.info("No stocks traded yet.")
        with c2:
            st.markdown("###### Sector Breakdown")
            sec_b = conc_data.get("sector_breakdown", {})
            if sec_b:
                df_sec = pd.DataFrame.from_dict(sec_b, orient="index")
                df_sec.index.name = "Sector"
                st.dataframe(df_sec.reset_index(), use_container_width=True, hide_index=True)
            else:
                st.info("No sectors traded yet.")

    with tab_stats:
        st.markdown("##### Statistical Validation & Confidence Intervals (95% Level)")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            render_metric_card("Win Rate 95% CI", stats_data.get("win_rate_ci_display", "N/A — INSUFFICIENT DATA"), subtext="Wilson Score Interval")
        with s_col2:
            render_metric_card("Mean Return 95% CI", stats_data.get("mean_return_ci_display", "N/A — INSUFFICIENT DATA"), subtext="Newey-West / Student-t Adjusted")

        st.caption(stats_data.get("dependency_adjustment_note", ""))

        st.markdown("###### Statistical Limitations & Sample Warnings:")
        warnings_list = stats_data.get("sample_size_warnings", [])
        if warnings_list:
            for w in warnings_list:
                st.warning(f"⚠️ {w}")
        else:
            st.success("Sample size exceeds minimum statistical threshold (n >= 100).")

    with tab_costs:
        st.markdown("##### Itemized Indian Statutory Friction Attribution")
        c_item1, c_item2 = st.columns([1, 1])
        with c_item1:
            st.markdown(f"- **Brokerage (₹0 discount equity delivery):** ₹{costs_data.get('brokerage_inr', 0.0):,.2f}")
            st.markdown(f"- **STT (0.1% Buy + 0.1% Sell):** ₹{costs_data.get('stt_inr', 0.0):,.2f}")
            st.markdown(f"- **DP Charges (₹15.93 / scrip sell):** ₹{costs_data.get('dp_charges_inr', 0.0):,.2f}")
            st.markdown(f"- **Slippage Allowance (5 bps / side):** ₹{costs_data.get('slippage_inr', 0.0):,.2f}")
            st.markdown(f"- **Exchange Charges (0.00297%):** ₹{costs_data.get('exchange_charges_inr', 0.0):,.2f}")
            st.markdown(f"- **GST (18% on fees):** ₹{costs_data.get('gst_inr', 0.0):,.2f}")
            st.markdown(f"- **Stamp Duty (0.015% buy):** ₹{costs_data.get('stamp_duty_inr', 0.0):,.2f}")
            st.markdown(f"- **SEBI Charges (₹10/crore):** ₹{costs_data.get('sebi_charges_inr', 0.0):,.2f}")
            st.markdown(f"**Total Transaction Friction Paid:** {fmt.get('total_costs', '₹0.00')}")
        with c_item2:
            c_vals = [
                costs_data.get('stt_inr', 0.0),
                costs_data.get('dp_charges_inr', 0.0),
                costs_data.get('slippage_inr', 0.0),
                costs_data.get('exchange_charges_inr', 0.0),
                costs_data.get('gst_inr', 0.0),
                costs_data.get('stamp_duty_inr', 0.0),
            ]
            if sum(c_vals) > 0:
                fig_cost_pie = go.Figure(data=[go.Pie(
                    labels=["STT", "DP Charges", "Slippage", "Exchange Charges", "GST", "Stamp Duty"],
                    values=c_vals,
                    hole=0.4,
                )])
                fig_cost_pie.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_cost_pie, use_container_width=True)
            else:
                st.info("Itemized statutory breakdown chart will populate automatically as trades complete.")

    with tab_method:
        st.markdown(
            """
            ##### Frozen Evaluation Protocol Rules (Phase 12H / 12H.1)
            - **Frozen Strategy:** `ExpD_RegimeGated_ExpB` (Version: `1.0.0-FROZEN`)
            - **Cryptographic Fingerprint:** Manifest SHA-256 verified against source code files.
            - **Macro Regime Gating:** Hard gate; trades are initiated **only** when macro market regime is `BULLISH` or `STRONG_BULLISH`.
            - **Zero-Sample Reporting Audits:** Undefined metrics display explicit `N/A` statuses rather than misleading numeric zeros.
            - **Adverse Execution:** If both Target and Stop Loss are triggered on the same bar, Stop Loss is assumed triggered first.
            - **Gap Execution:** If open price gaps below stop loss, fill occurs adversely at the opening price.
            - **Max Holding Period:** 5 trading sessions; position exits on 5th day close if not stopped or targeted earlier.
            - **Risk Budget:** Max 15% capital per position, max 2% account equity risk, max 5 concurrent open positions.
            - **Checkpoint Milestones:** Checkpoint A (30 trades), Checkpoint B (60 trades), Checkpoint C (100+ trades).
            - **Statutory Non-Double-Counting:** Flat DP charge (₹15.93) is added outside trade GST base.
            - **Retrospective Integrity:** Zero post-hoc exclusions of losing trades.
            """
        )


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - Forward Paper Trading", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    render_forward_paper_trading_page()

