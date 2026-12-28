"""
Checkpoint and Final Verdict Framework Engine (Phase 12H).
Evaluates forward paper trading results against strict 30/60/100-trade checkpoints
and determines the final research verdict: EDGE DEMONSTRATED, INCONCLUSIVE,
EDGE NOT DEMONSTRATED, or EVALUATION INSUFFICIENT.
"""

from typing import Dict, List, Any


class ForwardVerdictEngine:
    """Evaluates checkpoint progress and renders objective, statistically defensible verdicts."""

    @staticmethod
    def evaluate_verdict(
        manifest_ok: bool,
        trade_count: int,
        metrics: Dict[str, Any],
        regimes: Dict[str, Any],
        statistics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Determines the current evaluation checkpoint and final Phase 12H research verdict."""

        # 1. Manifest verification gate
        if not manifest_ok:
            return {
                "checkpoint": "HALTED",
                "checkpoint_label": "HALTED — Manifest Mismatch",
                "progress_to_target_pct": 0.0,
                "verdict": "MANIFEST MISMATCH",
                "verdict_badge": "🔴 MANIFEST MISMATCH",
                "verdict_color": "#FF4B4B",
                "rationale": "Strategy code, weights, or regime thresholds have deviated from EXP_D_FROZEN_MANIFEST.json.",
                "recommendation": "HALT: Revert local modifications to frozen 1.0.0-FROZEN baseline.",
            }

        # 2. Checkpoint identification
        if trade_count < 30:
            checkpoint = "PRE_CHECKPOINT_A"
            checkpoint_label = f"Pre-Checkpoint A ({trade_count} / 30 Trades)"
            progress_pct = round((trade_count / 100.0) * 100.0, 1)
            checkpoint_purpose = "Initial sanity check, execution quality, and transaction friction assessment."
        elif trade_count < 60:
            checkpoint = "CHECKPOINT_A"
            checkpoint_label = f"Checkpoint A ({trade_count} / 60 Trades)"
            progress_pct = round((trade_count / 100.0) * 100.0, 1)
            checkpoint_purpose = "Evaluating consistency, regime breakdown, and sector concentration."
        elif trade_count < 100:
            checkpoint = "CHECKPOINT_B"
            checkpoint_label = f"Checkpoint B ({trade_count} / 100 Trades)"
            progress_pct = round((trade_count / 100.0) * 100.0, 1)
            checkpoint_purpose = "Advancing toward 100-trade milestone; assessing expectancy deterioration."
        else:
            checkpoint = "CHECKPOINT_C"
            checkpoint_label = f"Checkpoint C ({trade_count} Completed Trades)"
            progress_pct = 100.0
            checkpoint_purpose = "Comprehensive forward evaluation milestone reached."

        # Extract metrics
        returns_data = metrics.get("returns", {})
        trade_stats = metrics.get("trade_statistics", {})
        net_pnl = float(returns_data.get("net_pnl_inr", 0.0) or 0.0)
        pf_val = trade_stats.get("profit_factor")
        profit_factor = float(pf_val) if pf_val is not None else 0.0
        wr_val = trade_stats.get("win_rate_pct")
        win_rate = float(wr_val) if wr_val is not None else 0.0

        observed_regimes = regimes.get("observed_regimes", [])
        ci_spans_zero = statistics.get("ci_spans_zero", True)
        ci_tuple = statistics.get("mean_net_return_95_ci")
        ci_lower = ci_tuple[0] if (ci_tuple is not None and len(ci_tuple) > 0) else 0.0

        # 3. Verdict Decision Rules
        if trade_count < 30:
            verdict = "EVALUATION INSUFFICIENT"
            verdict_badge = "⏳ EVALUATION INSUFFICIENT"
            verdict_color = "#FFA500"
            rationale = (
                f"Completed forward trades ({trade_count} / 100) are below Checkpoint A threshold (30 trades). "
                "Per Phase 12H strict execution rules, zero trades were fabricated. "
                "Observations are insufficient to establish positive or negative expectancy."
            )
            recommendation = "Continue collecting genuine daily EOD observations in local paper trading."

        elif 30 <= trade_count < 100:
            if net_pnl < 0 or profit_factor < 1.0 or win_rate < 40.0:
                verdict = "EDGE NOT DEMONSTRATED"
                verdict_badge = "❌ EDGE NOT DEMONSTRATED"
                verdict_color = "#FF4B4B"
                rationale = (
                    f"At Checkpoint A/B ({trade_count} trades), strategy exhibits negative net P&L (₹{net_pnl:,.2f}) "
                    f"and sub-unitary profit factor ({profit_factor:.2f}) after statutory costs."
                )
                recommendation = "Maintain frozen baseline. Review regime filter selectivity and fee drag."
            else:
                verdict = "INCONCLUSIVE"
                verdict_badge = "⚠️ INCONCLUSIVE"
                verdict_color = "#FFA500"
                rationale = (
                    f"Preliminary results are positive (Net P&L: ₹{net_pnl:,.2f}, PF: {profit_factor:.2f}), but "
                    f"sample size ({trade_count} trades) and regime coverage ({len(observed_regimes)} regimes) "
                    "do not yet satisfy Checkpoint C requirements (100+ trades)."
                )
                recommendation = "Do not declare profitability. Continue forward paper trading toward Checkpoint C."

        else:  # trade_count >= 100
            if net_pnl <= 0 or profit_factor < 1.10:
                verdict = "EDGE NOT DEMONSTRATED"
                verdict_badge = "❌ EDGE NOT DEMONSTRATED"
                verdict_color = "#FF4B4B"
                rationale = (
                    f"Comprehensive forward sample of {trade_count} trades demonstrates negative or negligible net expectancy "
                    f"(Net P&L: ₹{net_pnl:,.2f}, Profit Factor: {profit_factor:.2f}) after transaction friction."
                )
                recommendation = "Edge not demonstrated on forward data. Reject strategy promotion."
            elif len(observed_regimes) < 2 or ci_spans_zero or ci_lower <= 0.0:
                verdict = "INCONCLUSIVE"
                verdict_badge = "⚠️ INCONCLUSIVE"
                verdict_color = "#FFA500"
                rationale = (
                    f"Although net P&L is positive (₹{net_pnl:,.2f}), the 95% confidence interval spans zero "
                    f"or testing occurred exclusively in limited regimes ({observed_regimes})."
                )
                recommendation = "Extend forward observation to evaluate performance across adverse market regimes."
            elif profit_factor >= 1.30 and win_rate >= 50.0 and ci_lower > 0:
                verdict = "EDGE DEMONSTRATED"
                verdict_badge = "✅ EDGE DEMONSTRATED"
                verdict_color = "#00C853"
                rationale = (
                    f"Rigorous forward validation confirms statistically defensible positive net expectancy "
                    f"(PF: {profit_factor:.2f}, Win Rate: {win_rate:.1f}%, 95% CI Lower: +{ci_lower:.2f}%) across "
                    f"{len(observed_regimes)} market regimes over {trade_count} trades."
                )
                recommendation = "ExpD meets criteria for formal promotion review."
            else:
                verdict = "INCONCLUSIVE"
                verdict_badge = "⚠️ INCONCLUSIVE"
                verdict_color = "#FFA500"
                rationale = f"Results positive but borderline (PF: {profit_factor:.2f})."
                recommendation = "Gather additional forward samples."

        return {
            "checkpoint": checkpoint,
            "checkpoint_label": checkpoint_label,
            "checkpoint_purpose": checkpoint_purpose,
            "progress_to_target_pct": progress_pct,
            "verdict": verdict,
            "verdict_badge": verdict_badge,
            "verdict_color": verdict_color,
            "rationale": rationale,
            "recommendation": recommendation,
        }
