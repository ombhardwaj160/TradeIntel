"""Render the results of the corrected-calendar research run."""
import argparse
from pathlib import Path

import pandas as pd

from dataset import read
from evaluate import block_intervals


def perc(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}%}"


def number(value, decimals=4):
    return "—" if value is None else f"{value:.{decimals}f}"


def write_report(root, verification, tests):
    e = read(root / "evaluation.json")
    m = read(root / "dataset_manifest.json")
    p = read(root / "experiment_manifest.json")
    d = read(root / "development_selection.json")
    resource = read(root / "dataset_resources.json")
    protect = read(root / "protected_verification.json")
    v = read(verification)
    prior_fits = p.get("previous_fit_attempts", 0)
    curve = e["selective_curve"]
    ten = curve[2]
    ctrl = e["probability"]["control_p"]
    model = e["probability"]["p"]
    base = e["probability"]["prevalence"]
    details = e["economics"]["strategies"]
    economic = e["economic_diagnostics"]
    frozen = e["frozen_comparison"]
    intervals = e["paired_intervals"]
    joined = pd.read_parquet(root / "historical_predictions.parquet", columns=["session", "eligible", "expected_return", "target"])
    labelled = joined.loc[joined.eligible & joined.target.notna()]
    date_errors = (labelled.target.abs() - (labelled.expected_return-labelled.target).abs()).groupby(labelled.session).mean()
    mae_bounds = block_intervals(date_errors, p["seed"])["10"]["ci95"]
    first, last = e["final_dates"]
    rank = e["ranking"]
    selected_correct = ten["controls"]["always_not_up"]["accuracy"]
    mae = e["return_error"]["expected_return"]["mae"]
    mae0 = e["return_error"]["zero_return"]["mae"]
    fit_dist = v["distribution"]["train"]
    eval_dist = v["distribution"]["final_exploratory"]
    rel = (1-mae/mae0)*100

    content = [
        "# TradeIntel predictive engine results",
        "",
        "8 December 2026, IST",
        "",
        "**No research challenger qualified.** On the matched exploratory evaluation, "
        f"the frozen rule reached **{perc(selected_correct)}** direction accuracy at the 10% coverage target, "
        f"with **{perc(ten['balanced_accuracy'])}** balanced accuracy. "
        f"Always NOT-UP scored **{perc(ten['controls']['always_not_up']['matched_control_accuracy'])}** on those same rows. "
        f"The independent return estimate reduced MAE from **{perc(mae0, 3)}** to **{perc(mae, 3)}**, a **{rel:.2f}%** relative decrease. "
        f"It ranked stocks worse than low-volatility plus liquidity. The strategy proposed {details['challenger']['proposed']} paper orders.",
        "",
        "## Dataset and experiment",
        "",
        f"- Five SHA-256-pinned NSE archive inputs contained {m['raw_rows']:,} source rows. "
        f"The feature panel retained {m['rows']:,} rows and {m['labels']:,} observed H1 archive labels over {len(m['dates']):,} scored-or-empty calendar slots. "
        f"The panel excludes {m['identity_ambiguous_rows']} ambiguous eligible-identity rows and {m['price_or_volume_invalid_rows']} invalid candidate bars at the raw-bar gate. "
        f"There are {len(m['source_missing_sessions'])} expected sessions with no archive input. Venue, ISIN, ticker, series, decision date and source version are preserved. "
        "As-traded prices require positive OHLCV, prior-close continuity to ₹0.005 and a complete 31-session stock path.",
        f"- The first run treated 31 uncollected January–February 2021 dates as absent from the calendar. "
        "The corrected run restores their scheduled slots with missing data. The original receipts and results remain available for audit and were superseded because of that continuity defect. "
        f"The data correction used no performance results. The target, windows, estimator configuration, selection rules and gates stayed fixed. "
        f"The original run used {prior_fits} fits and the corrected run used {d['fit_attempts']}, for **{prior_fits + d['fit_attempts']}/32** attempts across both.",
        f"- Training used {d['train_labelled_rows']:,} labelled rows on {d['train_dates']} dates ({' to '.join(d['training_partition'])}). "
        f"OOF weighting used {d['mistake_oof']['rows']:,} predictions on {d['mistake_oof']['dates']} dates. "
        f"Separate calibration used {d['calibration_rows']:,} rows on {d['calibration_dates']} dates. Development selection used {d['rows']:,} on {d['dates']} dates. "
        f"The sealed final exploratory sample covered {e['final_slots']} trading slots ({first} to {last}), {e['feature_rows']:,} stock-date keys, "
        f"and {e['labelled_rows']:,} eligible labelled decisions. There were {e['unresolved_labels']:,} unresolved labels before the uncertainty screen.",
        "- The target is next regular-session open-to-close direction, with zero counted as NOT-UP. Features use completed origin bars only, with a pre-09:00 IST decision clock. "
        "Special-session bars contribute to historical lookbacks and special origins and entries are omitted. "
        "Chronological partitions group stocks by date, purge forward label ends and apply a two-session embargo. The latest label is 27 February 2023. "
        "The stricter research boundary excludes both quarantine windows and all December outcomes. No historical period is claimed untouched.",
        f"- Median origin universe was {fit_dist['per_date_stock_counts'][1]:,.0f} stocks in training and {eval_dist['per_date_stock_counts'][1]:,.0f} in evaluation. "
        f"Median lagged 20-session market proxy return changed from {perc(fit_dist['features']['market_ret20']['p05_p50_p95'][1])} to {perc(eval_dist['features']['market_ret20']['p05_p50_p95'][1])}. "
        "The market proxy is equal-weight eligible NSE EQ, and the sector flag is missing on every row. Original release-time vintages and dated sector membership were unavailable. "
        "These data support stock-only exploratory work, with no strict point-in-time rows.",
        "- A research-only official benchmark assembler includes clocked special-session evidence and fails closed on a missing or late print. "
        "The archived 8 November 2026 official NIFTY 50 print was observed on 3 December in TradeIntel. It cannot establish availability for the original November decision window. "
        "The fixture covers that exact session slot and the as-of rejection. [NSE archive index report](https://nsearchives.nseindia.com/content/indices/ind_close_all_08112026.csv)",
        "",
        "## Matched results",
        "",
        "| Metric | Baseline | Research result |",
        "| --- | ---: | ---: |",
        f"| Direction accuracy at 10% target | Price/volume {perc(ten['controls']['price_volume']['matched_control_accuracy'])} | {perc(selected_correct)} |",
        f"| Full eligible date-equal ROC AUC | Price/volume {number(ctrl['roc_auc'])} | {number(model['roc_auc'])} |",
        f"| Full eligible date-equal PR AUC | Price/volume {number(ctrl['pr_auc'])} | {number(model['pr_auc'])} |",
        f"| Brier | Price/volume {number(ctrl['brier'], 5)} | {number(model['brier'], 5)} |",
        f"| Log loss | Price/volume {number(ctrl['log_loss'], 5)} | {number(model['log_loss'], 5)} |",
        f"| Calibration error | Price/volume {perc(ctrl['ece'])} | {perc(model['ece'])} |",
        f"| Return MAE | Zero-return {perc(mae0,3)} | {perc(mae,3)} |",
        f"| Return RMSE | Zero-return {perc(e['return_error']['zero_return']['rmse'],3)} | {perc(e['return_error']['expected_return']['rmse'],3)} |",
        f"| Rank IC | Low-volatility/liquidity {number(rank['factor']['ic'])} | {number(rank['return']['ic'])} |",
        f"| Top 20 minus bottom 20 return | Low-volatility/liquidity {perc(rank['factor']['top20_bottom20'],3)} | {perc(rank['return']['top20_bottom20'],3)} |",
        f"| Downside breach rate | 10% target | {perc(e['downside']['all']['coverage'])} overall, {perc(e['downside']['high']['coverage'])} in high volatility |",
        "",
        f"At the registered 10% coverage target, the matched price/volume accuracy gain was {perc(ten['controls']['price_volume']['paired_gain'], 3)} "
        f"and the issued directions appeared on {ten['up_dates']} UP dates and {ten['not_up_dates']} NOT-UP dates. "
        "All six coverage targets used the same eligible-universe denominator and compared baselines on identical resolved keys. "
        "The JSON includes per-side precision and recall, confusion counts, reliability bins and separate close-to-close diagnostics.",
        "",
        "| Target | Issued | Resolved | Accuracy | Always NOT-UP | Always UP | Balanced accuracy |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in curve:
        controls = row["controls"]
        content.append(f"| {perc(row['target'],0)} | {row['issued']:,} | {row['scored']:,} | "
                       f"{perc(controls['price_volume']['accuracy'])} | {perc(controls['always_not_up']['matched_control_accuracy'])} | "
                       f"{perc(controls['always_up']['matched_control_accuracy'])} | {perc(row['balanced_accuracy'])} |")
    content.extend([
        "",
        f"The descriptive 10-date paired block interval for the MAE reduction is **{perc(mae_bounds[0],3)} to {perc(mae_bounds[1],3)}** in absolute return units. "
        f"The rank-IC change versus low-volatility/liquidity was {number(intervals['rank_ic']['10']['estimate'])} "
        f"with a 10-date 95% interval of {number(intervals['rank_ic']['10']['ci95'][0])} to {number(intervals['rank_ic']['10']['ci95'][1])}. "
        "The registered directional and ranking gates use 5-, 10- and 20-date paired moving blocks with four-endpoint Bonferroni adjustment. "
        "Exploratory uncertainty does not validate the 65/70/80/90% prospective tiers.",
        "",
        f"The sealed H1 Phase 11 match covers {frozen['rows']:,} rows on {frozen['dates']} sessions. "
        f"The new return estimate scored {number(frozen['ranking']['expected_return']['ic'])} rank IC versus "
        f"{number(frozen['ranking']['v2_ranker']['ic'])} for V2 and {number(frozen['ranking']['signal_ranker_factor']['ic'])} for the V2/factor blend. "
        f"V2 XGBoost return MAE was {perc(frozen['ranking']['v2_xgboost']['mae'],3)} on that subset. "
        "The December production AI and calibrated XGBoost use a separate close-to-close target and published snapshot contract, which prevent a before/after comparison.",
        "",
        "## Models and failed approaches",
        "",
        f"- The daily market model had one training row per date. The residual specialist used historical beta and next-session residual labels strictly in training. "
        f"The fixed collaboration had Brier {number(e['probability']['raw_p']['brier'],5)}, versus {number(e['probability']['stock_p']['brier'],5)} for the stock specialist "
        f"and {number(base['brier'],5)} for constant training prevalence. The registered selection rule kept `{d['policy']}`. The collaboration failed the matched performance gate.",
        f"- Chronological Platt Brier was {number(e['probability']['calibrated_p']['brier'],5)} and calibration error was {perc(e['probability']['calibrated_p']['ece'])}. "
        f"Development Brier was {number(d['date_equal_brier']['calibrated_p'],5)} calibrated and {number(d['date_equal_brier']['raw_p'],5)} raw. "
        "The calibration choice was made before final scoring.",
        f"- The capped mistake-weighted fit had final Brier {number(e['probability']['weighted_p']['brier'],5)}. "
        "It missed the preregistered development improvement threshold and was kept as a comparison. This OOF analysis provides no adaptive eligibility evidence.",
        f"- The downside head fell below 10% coverage overall, with conditional results in the machine-readable output. "
        f"The separate one-share net and profitability heads had {economic['rows']:,} evaluated scenario labels, including {economic['positive']:,} positive labels. "
        f"The long rule selected {economic['profitable_signals']} profitable-opportunity calls, with recall {perc(economic['recall'])} and precision {perc(economic['precision'])}. "
        "The sector specialist was excluded for missing historical membership evidence.",
        "",
        "## Hypothetical shared-cash replay",
        "",
        "The native replay reserves ₹1,000 in shared capital, caps each allocation at ₹200 and all-in initial stop risk at ₹10, and limits entry to whole shares. "
        "Prior-close sizing sets the quantity ceiling before entry. The opening gap, cash, risk and liquidity checks can reduce or reject that size. "
        "Long positions close intraday, stop touches take precedence, and sale proceeds remain unavailable until a later session. "
        "The dated cost scenario uses the charge schedule reviewed on 8 December 2026, including brokerage, sell STT, buy stamp duty, exchange, SEBI, investor-protection and GST charges. "
        "Delivery-side DP applies to the conservative stop-risk reserve. Actual product charges are intraday. Fee totals are continuous estimates pending historical tariffs and contract-note rounding. "
        "There are zero observed fills. [Groww pricing](https://groww.in/pricing)",
        "",
        "| Strategy | Proposed | Fills | Fill dates | Gross ₹ | Charges ₹ | Net ₹ | Max drawdown | Turnover ₹ | +15 bp/leg net ₹ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in [("challenger", "Research rule"), ("price_volume", "Price/volume"),
                       ("low_vol_liquidity", "Low-volatility/liquidity"), ("no_trade", "No trade")]:
        r, stress = details[key], details[key + "_adverse"]
        content.append(f"| {label} | {r['proposed']} | {r['fills']} | {len(r['fill_dates'])} | "
                       f"{r['gross_inr']:.2f} | {r['costs_inr']:.2f} | {r['net_inr']:.2f} | "
                       f"{perc(r['peak_drawdown'])} | {r['turnover_inr']:.2f} | {stress['net_inr']:.2f} |")
    content.extend([
        "",
        "Adverse runs can take different fills because fee-aware sizing and drawdown can reject earlier orders. "
        "The machine-readable result includes rejection reasons, trade dates, per-leg cost totals and settlement balances. "
        "Gross minus charges reconciles to net, and ending settled plus unsettled cash reconciles to starting capital plus net.",
        "",
        "## Verification and governance",
        "",
        f"- The corrected dataset took {resource['seconds']:.1f} s and peaked at {resource['peak_job_commit_bytes']/2**30:.2f} GiB committed. "
        f"Fitting and scoring took {e['evaluation_resources']['seconds']:.1f} s and peaked at {e['evaluation_resources']['peak_job_commit_bytes']/2**30:.2f} GiB committed. "
        "The guarded workers used a two-CPU affinity and 4 GiB Windows job limit. No paid services were used.",
        f"- All {d['fit_attempts']} corrected fit attempts are accounted for in the receipt and all {d['checked_reload_rows']} checked predictions matched a fresh CLI reload exactly. "
        f"Independent verification checked {v['panel_rows']:,} unique panel keys, hash pins, and simulated cash reconciliation. {tests}",
        f"- The read-only before/after check verified all {protect['directions']['unchanged']:,} original shadow rows and "
        f"{protect['profit']['unchanged']:,} profit rows, pinned model files, project policies, and the enabled scheduler XML. "
        "The existing 120-origin and 3,000-outcome learning thresholds, 20-origin cooldown and three-failure limit remain in force. "
        "The 240-session and 80-session protocols remain dormant. No research model enters production.",
        f"- Corrected dataset SHA-256 `{e['hashes']['panel']}`. Model and preprocessing SHA-256 `{e['hashes']['model_bundle']}`.",
        "",
        "The best observed improvement was expected-return MAE versus zero on this exploratory cohort. "
        "The next experiment should compare a frozen return model with the existing V2 Ridge and XGBoost return estimators on the same independently timed future observations, after the separate prospective protocol is approved.",
        "",
        "## Skill evidence",
        "",
        "Skill files were resolved under the checkout’s `.agents/skills/<skill>/SKILL.md`. The fallback host copies supplied test-driven development, test engineering and code review guidance where applicable.",
        "",
        "| Skill | Applied evidence |",
        "| --- | --- |",
        "| Quant research, prediction diagnostics | `experiment_manifest.json` freezes purged date splits, candidates, exact matching and block inference. `evaluation.json` records calibration, residual errors and regime/missingness slices. |",
        "| Data integrity, systematic debugging | `dataset_manifest.json` records five source pins, missing slots and calendar exceptions. The archive-gap fixture catches the cause of the superseded run. The special-session fixture tests missing or late official index prints. |",
        "| Adaptive learning | OOF weights use earlier residuals only. Read-only hashes protect existing policies and prospective drafts. No research outcome counted toward live eligibility. |",
        "| Backtesting, risk engine | `paper_simulation_receipt.json` records native orders and settlement simulation. An adverse-cost scenario and independent cash/risk assertions cover the affected replay path. |",
        "| Market intelligence | Lagged breadth and aggregate market conditions were built from the archived eligible NSE EQ universe. A standalone current-market briefing was outside this experiment. |",
        "| Credit optimizer | Reused the prior recovery and Phase 11 receipts, stored large artifacts on D:, and skipped the completed inference audit. |",
        "| Test-driven development, test engineer, code review | Ran new regression contracts and existing matched evaluator, fee and accounting tests. Reviewed normal inference, source hashes, risk and late-price boundaries. |",
        "| Verification before completion | `verify_run.py` and `preservation.py after` checked hashes, fits, outputs and scheduler. The inference CLI produced bit-for-bit identical published fixture scores. |",
        "",
    ])
    return "\n".join(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--tests", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(write_report(args.run, args.verification, args.tests), encoding="utf-8")


if __name__ == "__main__":
    main()

