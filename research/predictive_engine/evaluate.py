"""Date-weighted diagnostics and frozen comparisons."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import digest, read
from engine import KEY, matched_curve, select_fraction


def mean(values):
    a = np.asarray(values, dtype=float)
    valid = a[np.isfinite(a)]
    return float(valid.mean()) if len(valid) else None


def block_intervals(values, seed, family=4):
    a = np.asarray(values, dtype=float)
    result = {}
    for length in (5, 10, 20):
        n = len(a)
        available = np.isfinite(a)
        observed = int(available.sum())
        supported_blocks = sum(available[i:i+length].any() for i in range(0, n-length+1, length))
        row = dict(slots=n, scored_dates=observed, disjoint_scored_blocks=int(supported_blocks), estimate=mean(a))
        if supported_blocks >= 4:
            rng = np.random.default_rng(seed + length)
            jumps = rng.integers(0, n - length + 1, size=(2500, (n + length - 1) // length))
            slots = (jumps[:, :, None] + np.arange(length)).reshape(2500, -1)[:, :n]
            draws = a[slots]
            counts = np.isfinite(draws).sum(axis=1)
            samples = np.nansum(draws[counts > 0], axis=1) / counts[counts > 0]
            row.update(adjusted_lower=float(np.quantile(samples, .05 / family)),
                       ci95=np.quantile(samples, [.025, .975]).tolist())
        else:
            row.update(adjusted_lower=None, ci95=None)
        result[str(length)] = row
    return result


def calibration(frame, name):
    data = frame.loc[frame.actual.notna() & frame[name].between(0, 1)]
    p = data[name].to_numpy(float)
    y = data.actual.to_numpy(float)
    enriched = data[["session"]].assign(p=p, y=y, brier=(p-y)**2,
                                       log_loss=-(y*np.log(np.clip(p, 1e-6, 1.)) +
                                                  (1-y)*np.log(np.clip(1-p, 1e-6, 1.))),
                                       bin=np.minimum((p*10).astype(int), 9))
    daily = enriched.groupby("session", sort=False)
    values = daily[["brier", "log_loss"]].mean().mean()
    by_bin = enriched.groupby(["session", "bin"]).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    by_bin["absolute_weighted_error"] = (by_bin.p - by_bin.y).abs() * by_bin.n
    ece = (by_bin.absolute_weighted_error.groupby(level=0).sum() / by_bin.n.groupby(level=0).sum()).mean()
    aucs, aps = [], []
    for _, group in daily:
        if group.y.nunique() == 2:
            aucs.append(roc_auc_score(group.y, group.p))
            aps.append(average_precision_score(group.y, group.p))
    reliability = [dict(bin=int(i), n=int(len(g)), mean_p=float(g.p.mean()), up_frequency=float(g.y.mean()))
                   for i, g in enriched.groupby("bin")]
    return dict(rows=len(data), dates=daily.ngroups, brier=mean([values.brier]), log_loss=mean([values.log_loss]),
                ece=mean([ece]), roc_auc=mean(aucs), pr_auc=mean(aps), auc_dates=len(aucs), reliability=reliability,
                probability_p10_p50_p90=np.quantile(p, [.1, .5, .9]).tolist() if len(p) else [])


def ranking(frame, name):
    data = frame.dropna(subset=["target", name])
    per_date = {}
    for day, group in data.groupby("session", sort=True):
        if len(group) < 40 or group[name].nunique() < 2 or group.target.nunique() < 2:
            continue
        ordered = group.sort_values([name, "isin"], kind="stable")
        per_date[day] = dict(ic=float(group[name].rank().corr(group.target.rank())),
                             top_minus_bottom=float(ordered.target.tail(20).mean()-ordered.target.head(20).mean()))
    summary = dict(rows=len(data), dates=len(per_date), ic=mean([x["ic"] for x in per_date.values()]),
                   top20_bottom20=mean([x["top_minus_bottom"] for x in per_date.values()]))
    return summary, pd.DataFrame.from_dict(per_date, orient="index").rename_axis("session")


def quantile_score(frame):
    enriched = frame.dropna(subset=["downside", "downside_q10"]).copy()
    enriched["breach"] = enriched.downside.le(enriched.downside_q10)
    enriched["positive_return"] = enriched.target.gt(0)
    result = {"all": dict(rows=len(enriched), dates=enriched.session.nunique(),
                           coverage=mean(enriched.groupby("session").breach.mean()))}
    for name, group in enriched.groupby("volatility"):
        result[name] = dict(rows=len(group), dates=group.session.nunique(),
                            coverage=mean(group.groupby("session").breach.mean()))
    return result


def slices(frame):
    values = frame.loc[frame.actual.notna() & frame.eligible].copy()
    values["weighted_correct"] = values.weighted_p.ge(.5).eq(values.actual)
    values["stock_correct"] = values.stock_p.ge(.5).eq(values.actual)
    values["correct"] = values.p.ge(.5).eq(values.actual)
    values["control_correct"] = values.control.eq(values.actual)
    values["liquidity"] = np.where(values.groupby("session").value20.rank(pct=True) > .5, "upper", "lower")
    values["confidence"] = np.where((values.p - .5).abs() >= .05, "at_least_55pct", "under_55pct")
    values["direction_disagreement"] = values.stock_p.ge(.5).ne(values.market_p.ge(.5))
    fields = ["correct", "control_correct", "stock_correct", "weighted_correct"]
    results = {}
    for col in ["trend", "volatility", "liquidity", "confidence", "direction_disagreement", "sector_missing", "missing_stock_input"]:
        table = {}
        for key, g in values.groupby(col, observed=True):
            daily = g.groupby("session")[fields].mean().mean()
            table[str(key)] = dict(rows=len(g), dates=g.session.nunique(), **daily.to_dict())
        results[col] = table
    return results


def compare_frozen(frame, prior):
    meta = read(prior / "phase11/PHASE11_PANEL_RECEIPT.json")
    if digest(meta["path"]) != meta["sha256"]:
        raise ValueError("Frozen Phase 11 panel checksum changed")
    fields = [*KEY, "actual_1", "entry_day", "ret1", "v2_ranker", "v2_ridge", "v2_xgboost",
              "v2_logistic_control", "signal_ranker_factor", "signal_low_vol_liquidity"]
    historical = pd.read_parquet(meta["path"], columns=fields, filters=[("session","<","2023-02-28")])
    shared = frame.merge(historical, on=KEY, how="inner", validate="one_to_one", suffixes=("", "_frozen"))
    exact = (shared.target.notna() & shared.actual_1.notna() & shared.label_end.eq(shared.entry_day)
             & shared.eligible & np.isclose(shared.target, shared.actual_1, atol=2e-8, rtol=1e-6)
             & np.isclose(shared.ret1, shared.ret1_frozen, atol=2e-8, rtol=1e-6))
    scored = shared.loc[exact].dropna(subset=fields[-6:] + ["expected_return"])
    methods = ["expected_return", "factor", "v2_ranker", "v2_ridge", "v2_xgboost", "signal_ranker_factor"]
    if scored.empty:
        return dict(matched_keys=len(shared), rows=0, reason="No compatible labelled row")
    scores = {field: ranking(scored, field)[0] for field in methods}
    for field in ("expected_return", "v2_ridge", "v2_xgboost"):
        scores[field]["mae"] = mean((scored[field]-scored.target).abs().groupby(scored.session).mean())
    alternative = scored.assign(control=scored.v2_logistic_control.ge(.5))
    results = dict(matched_keys=len(shared), rows=len(scored), rejected_keys=len(shared)-len(scored),
                   dates=scored.session.nunique(), source_sha256=meta["sha256"], ranking=scores,
                   direction_p=calibration(scored, "p"), v2_price_volume_p=calibration(scored, "v2_logistic_control"),
                   direction_matched_10pct_vs_v2=matched_curve(alternative, "p", .1))
    return results


def evaluate(frame, date_slots, plan, prior):
    curve = [matched_curve(frame, "p", fraction) for fraction in plan["fraction"]]
    admitted = frame.loc[frame.actual.notna() & frame.eligible].copy()
    prob = {name: calibration(admitted, name) for name in
            ("control_p", "stock_p", "market_p", "raw_p", "calibrated_p", "weighted_p", "p", "prevalence")}
    ranked = admitted.dropna(subset=["factor"])
    ranking_metrics, daily_candidate = ranking(ranked, "expected_return")
    ranking_base, daily_base = ranking(ranked, "factor")
    rm = {}
    for col in ("expected_return", "zero_return"):
        error = admitted[col] - admitted.target
        rm[col] = dict(mae=mean(error.abs().groupby(admitted.session).mean()),
                       rmse=float(np.sqrt((error ** 2).groupby(admitted.session).mean().mean())))
    mask = select_fraction(frame, "p", .1) & frame.actual.notna()
    observed = frame.loc[mask]
    predicted = observed.p.ge(.5)
    expected = observed.actual.eq(predicted)
    endpoints = {}
    for name, comparator in [("always_up", True), ("always_not_up", False), ("price_volume", observed.control)]:
        daily = (expected.astype(float) - observed.actual.eq(comparator).astype(float)).groupby(observed.session).mean()
        endpoints[name] = block_intervals(daily.reindex(date_slots), plan["seed"])
    aligned = daily_candidate.ic - daily_base.ic
    endpoints["rank_ic"] = block_intervals(aligned.reindex(date_slots), plan["seed"])
    full_matched_control = matched_curve(frame.assign(p=frame.control_p), "p", 1.)
    directional = curve[2]
    gate = dict(minimum_dates=directional["issued_dates"] >= 80,
                minimum_resolved_coverage=directional["resolved_coverage"] >= .08,
                bilateral_dates=min(directional["up_dates"], directional["not_up_dates"]) >= 30,
                direction_gain=all((directional["controls"][k]["paired_gain"] or 0) >= .02
                                   for k in ("always_up", "always_not_up", "price_volume")),
                rank_gain=(mean(aligned) or 0) >= .01,
                adjusted_block_bounds=all((b["adjusted_lower"] or 0) > 0 for e in endpoints.values() for b in e.values()),
                independent_future_confirmation=False)
    comparable = compare_frozen(frame, prior)
    if comparable["rows"]:
        score = comparable["ranking"]["expected_return"]["ic"]
        stronger = max(comparable["ranking"][key]["ic"] for key in ["v2_ranker", "signal_ranker_factor"])
        gate["beats_compatible_frozen_ranker_on_overlap"] = score > stronger
    return dict(final_slots=len(date_slots), labelled_rows=len(admitted), feature_rows=len(frame),
                unresolved_labels=int(frame.target.isna().sum()),
                no_admitted_signal_dates=len(set(date_slots) - set(admitted.session)),
                probability=prob, selective_curve=curve, full_matched_price_volume=full_matched_control,
                return_error=rm, ranking={"return": ranking_metrics, "factor": ranking_base}, downside=quantile_score(admitted),
                paired_intervals=endpoints, mistake_slices=slices(frame), frozen_comparison=comparable,
                close_to_close_diagnostic=dict(rows=int(admitted.close_to_close.notna().sum()),
                    date_equal_accuracy=mean(admitted.p.ge(.5).eq(admitted.close_to_close.gt(0)).groupby(admitted.session).mean()),
                    date_equal_always_up=mean(admitted.close_to_close.gt(0).groupby(admitted.session).mean())),
                challenger_gates=gate, qualified=all(gate.values()))


def economic_diagnostics(frame):
    observed = frame.loc[frame.hypothetical_net_label.notna() & frame.expected_net_return.notna()]
    label = observed.hypothetical_net_label.gt(0)
    call = observed.p.ge(.5) & observed.expected_net_return.gt(0)
    tp, proposed, positive = int((label & call).sum()), int(call.sum()), int(label.sum())
    return dict(rows=len(observed), dates=observed.session.nunique(), true_positive=tp, positive=positive,
                profitable_signals=proposed, precision=tp/proposed if proposed else None,
                recall=tp/positive if positive else None,
                expected_net_mae=mean((observed.expected_net_return-observed.hypothetical_net_label).abs()
                                      .groupby(observed.session).mean()),
                probability=calibration(observed.assign(actual=label), "hypothetical_profit_probability"))

