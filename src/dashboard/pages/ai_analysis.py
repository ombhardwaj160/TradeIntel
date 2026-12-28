"""
Dedicated AI Analysis and Forecasting Model Audit Page.
Displays out-of-sample validation metrics, walk-forward results, Brier scores,
transaction cost impact, and prominent forensic 'EDGE NOT DEMONSTRATED' disclosures.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typing import Dict, Any, List
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.dashboard.pages.equity_forecast import render_equity_forecast


def render_ai_analysis_page(discovery=None, candle_store=None, manifests=None, on_demand=None):
    st.title("Stock Outlook")
    if discovery is not None:
        render_equity_forecast(discovery, candle_store, manifests, on_demand)
    st.divider()

    with st.expander("Model research and audit"):
        render_research()

def render_research():
    # 5. Phase 12E Forensic Strategy Research & Improvement Lab
    st.markdown("#### 🔬 Phase 12E Forensic Strategy Research Lab")
    st.caption("Isolated empirical research analyzing root causes of performance bottlenecks, cost drag, and experimental variants.")
    
    st.warning("⚠️ **RESEARCH ONLY**: The experimental strategies below are for offline statistical analysis and are strictly isolated from production order execution.", icon="🔬")

    res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs([
        "📊 Experimental Strategy Comparison",
        "🎯 Forecast Calibration Curve",
        "🌐 Macro Regime Breakdown",
        "🧾 Transaction Cost Audit",
    ])

    import json
    import os

    with res_tab1:
        st.markdown("##### Candidate Strategy Benchmark vs Baselines")
        reg_file = "experiments/phase12e/results/registry.json"
        if os.path.exists(reg_file):
            try:
                with open(reg_file, "r") as f:
                    reg_data = json.load(f)
                rows = []
                for item in reg_data:
                    wf = item.get("walk_forward", {})
                    ho = item.get("holdout", {})
                    rows.append({
                        "Strategy": item.get("strategy_id", "N/A"),
                        "Horizon": f"{item.get('horizon_bars', 5)}D",
                        "WF Trades": wf.get("trades", 0),
                        "WF WinRate": f"{wf.get('win_rate_pct', 0.0):.1f}%",
                        "WF Net Ret": f"{wf.get('avg_net_return_pct', 0.0):+.2f}%",
                        "WF PF": f"{wf.get('profit_factor', 1.0):.2f}",
                        "Holdout Trades": ho.get("trades", 0),
                        "Holdout WinRate": f"{ho.get('win_rate_pct', 0.0):.1f}%",
                        "Holdout Net Ret": f"{ho.get('avg_net_return_pct', 0.0):+.2f}%",
                        "Holdout PF": f"{ho.get('profit_factor', 1.0):.2f}",
                        "Forensic Verdict": item.get("verdict", "N/A"),
                    })
                df_reg = pd.DataFrame(rows)
                st.dataframe(df_reg, use_container_width=True, hide_index=True)
            except Exception as e:
                st.info(f"Registry data unavailable: {e}")
        else:
            st.info("Run `python experiments/phase12e/run_experiments.py` to populate registry.")

    with res_tab2:
        st.markdown("##### Empirical Calibration: Predicted Probability vs Realized Win Rate")
        audit_file = "experiments/phase12e/results/audit_metrics.json"
        if os.path.exists(audit_file):
            try:
                with open(audit_file, "r") as f:
                    am = json.load(f)
                b_stats = am.get("buckets", [])
                df_b = pd.DataFrame(b_stats)
                if not df_b.empty:
                    st.dataframe(df_b, use_container_width=True, hide_index=True)
                    
                    is_dark = str(st.session_state.get("theme", "light")).lower() == "dark"
                    plot_bg = "#1e293b" if is_dark else "#ffffff"
                    paper_bg = "#0f172a" if is_dark else "#f8fafc"
                    text_c = "#f8fafc" if is_dark else "#0f172a"

                    fig_cal = go.Figure()
                    fig_cal.add_trace(go.Bar(
                        x=df_b["Bucket"], y=df_b["Actual Positive Rate (%)"],
                        name="Actual Positive Rate (%)", marker_color="#3b82f6"
                    ))
                    fig_cal.add_trace(go.Scatter(
                        x=df_b["Bucket"], y=df_b["Avg Predicted Prob (%)"],
                        name="Avg Predicted Prob (%)", mode="lines+markers", line=dict(color="#eb5b3c", width=3)
                    ))
                    fig_cal.update_layout(
                        plot_bgcolor=plot_bg,
                        paper_bgcolor=paper_bg,
                        font=dict(color=text_c),
                        height=280,
                        margin=dict(l=10, r=10, t=10, b=10),
                        legend=dict(orientation="h", y=1.15, font=dict(color=text_c)),
                        yaxis_title="Percentage (%)",
                    )
                    st.plotly_chart(fig_cal, use_container_width=True)
                    st.caption("Forensic finding: Forecasts exhibit inverse calibration (BSS: -0.0125). High-confidence signals suffered lower win rates due to short-term mean-reversion.")
            except Exception as e:
                st.info(f"Calibration data unavailable: {e}")
        else:
            st.info("Calibration metrics not yet generated.")

    with res_tab3:
        st.markdown("##### Performance Breakdown by Macro Market Regime")
        if os.path.exists(audit_file):
            try:
                with open(audit_file, "r") as f:
                    am = json.load(f)
                r_stats = am.get("regime_stats", [])
                df_r = pd.DataFrame(r_stats)
                if not df_r.empty:
                    st.dataframe(df_r, use_container_width=True, hide_index=True)
                    st.caption("Key insight: Strategy achieved positive net returns ONLY during STRONG_BULLISH (+0.67%) and BULLISH (+0.46%) regimes. Unconditioned trading in BEARISH (-1.51%) and SIDEWAYS (-0.42%) erased all profits.")
            except Exception as e:
                st.info(f"Regime data unavailable: {e}")

    with res_tab4:
        st.markdown("##### Forensic Transaction Cost Friction Analysis")
        cost_audit_rows = [
            {"Trade Category": "Small Intraday Equity", "Turnover": "₹50,250", "Statutory Costs": "₹51.78", "Capital Drag": "0.207%", "DP Charge": "N/A (Intraday)", "Net Impact": "Manageable"},
            {"Trade Category": "Large Intraday Equity", "Turnover": "₹5,020,000", "Statutory Costs": "₹3,444.05", "Capital Drag": "0.138%", "DP Charge": "N/A (Intraday)", "Net Impact": "Lowest friction"},
            {"Trade Category": "Standard 5-Day Delivery Swing", "Turnover": "₹305,000", "Statutory Costs": "₹506.97", "Capital Drag": "0.338%", "DP Charge": "₹15.93 (Added)", "Net Impact": "Severe on small swings"},
            {"Trade Category": "Higher Turnover Delivery Swing", "Turnover": "₹3,050,000", "Statutory Costs": "₹4,926.41", "Capital Drag": "0.328%", "DP Charge": "₹15.93 (Added)", "Net Impact": "Threshold breakeven +0.33%"},
        ]
        st.dataframe(pd.DataFrame(cost_audit_rows), use_container_width=True, hide_index=True)
        st.caption("Discovery: Delivery trades experience ~0.33% statutory drag per completed roundtrip. A 5-day trade must generate >+0.34% purely to breakeven before generating net return.")

    st.markdown("---")

    # 6. Methodological Guidelines & Research Abstention Policy
    with st.expander("📖 Forensic Audit Principles & Abstention Policy"):
        st.markdown(
            """
            - **Honest Accounting**: Gross returns without realistic brokerage, STT, turnover charges, and slippage are strictly prohibited.
            - **Zero Data Leakage**: Features are derived exclusively from backward-looking causal rolling windows (no look-ahead).
            - **Strict Abstention Policy**: When the predicted directional probability is between 48% and 52%, the system defaults to `NO TRADE`.
            - **Corporate Action Integrity**: Price series are split-adjusted to prevent false structural signals from stock splits or bonus issuances.
            """
        )


if __name__ == "__main__":
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.dashboard.styles import get_custom_css

    st.set_page_config(page_title="AI Trading Intelligence - AI Analysis", layout="wide")
    st.markdown(get_custom_css(theme=st.session_state.get("theme", "light")), unsafe_allow_html=True)
    render_ai_analysis_page()

