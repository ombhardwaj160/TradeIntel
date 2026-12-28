"""Matched opportunity-study metrics and fixed preregistered policy selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import block_intervals, mean, ranking
from op_data import FEATURES, KEY
from op_models import EVENTS, empirical_inputs, scenario_net, stats, weighted_payoff, xmatrix
from op_replay import capital_screen, leg_cost


def assign(frame, prob, bundle):
    result = frame.copy()
    mixture = bundle["preprocessing"]
    x = result[[*FEATURES, *mixture.get("extra", ())]].to_numpy(dtype=float)
    z = abs((x-mixture["median"])/mixture["spread"])
    result["admitted"] = (np.isfinite(x).mean(axis=1) >= .92) & ((z > 8).mean(axis=1) <= .25)
    result["admitted"] &= result.stop_pct.notna() & result.target_pct.notna()
    result[["p_target","p_stop","p_expiry"]] = prob
    result["constant_probability"] = result.policy.map({k: v[0] for k, v in bundle["global_prob"].items()})
    empirical, gross_outcomes = empirical_inputs(bundle, result)
    result["prevalence_probability"] = empirical[:, 0]
    result["price_volume"] = (result.groupby(["session","policy"]).momentum5.rank(pct=True) +
                              result.groupby(["session","policy"]).relative_volume.rank(pct=True)) / 2
    result["atr_rank"] = result.atr14 / result.target_pct
    ref = result.origin_close.to_numpy(float)
    sigma = -result.negative_volatility20.to_numpy(float)
    ceiling = ref * (1 + np.minimum(.035, 1.5*np.maximum(sigma, .002)))
    q = np.ones(len(ref))
    adv = result.adv20.to_numpy(float)
    buy = leg_cost(ceiling, q, "buy", adv, sigma)[:, None]
    sell_prices = np.maximum(.05, ceiling[:,None]*(1+gross_outcomes))
    fees = buy + leg_cost(sell_prices, q[:,None], "sell", adv[:,None], sigma[:,None])
    payoffs = sell_prices - ceiling[:,None] - fees
    result["expected_net_pct"] = weighted_payoff(prob, payoffs)/ceiling
    if bundle.get("name") == "h5_conditional_logit":
        screen = capital_screen(result, prob, gross_outcomes)
        result[screen.columns] = screen
        result["expected_net_pct"] = screen.expected_return.where(screen.eligible_qty > 0)
    sample = xmatrix(result, bundle["preprocessing"])
    for target, est in bundle["independent"].items():
        result["estimate_" + target] = est.predict(sample)
    return result


def top(frame, score, fraction):
    selected = pd.Series(False, index=frame.index)
    for _, part in frame.groupby("session", sort=True):
        ranked = part.loc[part.admitted & part[score].notna()].sort_values(
            [score,"isin","symbol"], ascending=[False,True,True], kind="stable")
        selected.loc[ranked.head(int(np.ceil(len(part)*fraction))).index] = True
    return selected


def on_mask(frame, chosen):
    valid = frame.event.isin(EVENTS)
    target = frame.event.eq("target")
    resolved = frame.loc[chosen & valid]
    issued = int(chosen.sum())
    hits = int((chosen & target).sum())
    hit_by_date = resolved.event.eq("target").groupby(resolved.session).mean()
    known_hits = int(target.sum())
    issued_returns = frame.loc[chosen & frame.event.isin([*EVENTS, "ambiguous"]), ["session","scenario_net"]]
    net_daily = issued_returns.groupby("session").scenario_net.mean()
    return dict(issued=issued, issued_dates=frame.loc[chosen, "session"].nunique(), resolved=len(resolved),
                unresolved=issued-len(resolved), resolved_dates=len(hit_by_date),
                issued_coverage=issued/len(frame) if len(frame) else None,
                resolved_coverage=len(resolved)/len(frame) if len(frame) else None,
                resolved_fraction=len(resolved)/issued if issued else None,
                precision=hits/len(resolved) if len(resolved) else None,
                date_equal_precision=mean(hit_by_date),
                conservative_precision=hits/issued if issued else None,
                optimistic_ambiguity_bound=(hits+int((chosen & frame.event.eq("ambiguous")).sum()))/issued if issued else None,
                recall=hits/known_hits if known_hits else None, hits=hits,
                payoff_date_equal=mean(net_daily)), hit_by_date, net_daily


def coverage(frame, value, dates, seed, *, compare=True):
    mask = top(frame, "p_target", value)
    model, actual, fee = on_mask(frame, mask)
    selected = frame.loc[mask & frame.event.isin(EVENTS)]
    empirical = {
        col: dict(mean_probability=mean(selected.groupby("session")[col].mean()),
                  brier=mean(((selected[col]-selected.event.eq("target"))**2).groupby(selected.session).mean()))
        for col in ("p_target","constant_probability","prevalence_probability")
    }
    base_metrics, difference = {}, {}
    if compare:
        for score in ["price_volume","atr_rank","factor","prevalence_probability","constant_probability"]:
            other, comparator, cost = on_mask(frame, top(frame, score, value))
            base_metrics[score] = other
            pdif, ndif = (actual-comparator).reindex(dates), (fee-cost).reindex(dates)
            difference[score] = dict(paired_precision=mean(pdif), paired_net=mean(ndif))
            if value == .1 and score in ("price_volume","atr_rank"):
                difference[score].update(precision_intervals=block_intervals(pdif, seed),
                                         scenario_net_intervals=block_intervals(ndif, seed))
    return dict(coverage_target=value, total_origin_keys=len(frame), calendar_slots=len(dates),
                model=model, matched_selected_keys=empirical, controls=base_metrics, difference=difference)


def prepare_eval(frame):
    out = frame.copy()
    out["scenario_net"] = scenario_net(frame)
    return out


def choose_policy(selection, prob, bundle, dates, plan):
    scoring = prepare_eval(assign(selection, prob, bundle))
    rates = {}
    for policy in plan["policies"]:
        name = policy["id"]
        part = scoring.loc[scoring.policy.eq(name)]
        if part.empty:
            continue
        picked = coverage(part, .1, dates, plan["seed"])
        hit = picked["model"]
        score = picked["difference"]["price_volume"]["paired_precision"]
        enough = hit["resolved_dates"] >= 35 and (hit["resolved_fraction"] or 0) >= .75
        rates[name] = dict(date_equal_precision=hit["date_equal_precision"], resolved_dates=hit["resolved_dates"],
                           resolved_fraction=hit["resolved_fraction"], paired_gain=score, eligible=bool(enough))
    viable = [name for name in rates if rates[name]["eligible"] and rates[name]["paired_gain"] is not None]
    best = max(viable, key=lambda name: rates[name]["paired_gain"]) if viable else plan["policies"][0]["id"]
    return best, rates


def classification(frame, p):
    observed = frame.loc[frame.event.isin(EVENTS) & frame.admitted].copy()
    probs = p[frame.index.get_indexer(observed.index)]
    report = stats(observed, probs)
    auc, ap, dates = [], [], []
    for day, part in observed.groupby("session", sort=True):
        y = part.event.eq("target")
        if y.nunique() == 2:
            auc.append(roc_auc_score(y, part.p_target))
            ap.append(average_precision_score(y, part.p_target))
            dates.append(day)
    reliability = []
    for bin_no, data in observed.groupby(np.minimum((observed.p_target*10).astype(int), 9), sort=True):
        reliability.append(dict(bin=int(bin_no), rows=len(data), dates=data.session.nunique(),
                                predicted=float(data.p_target.mean()), target_rate=float(data.event.eq("target").mean())))
    report.update(roc_auc=mean(auc), pr_auc=mean(ap), auc_dates=len(dates), calibration_bins=reliability)
    return report


def research_metrics(selected, full, plan, dates):
    curve = [coverage(selected, f, dates, plan["seed"]) for f in plan["coverage"]]
    model = classification(selected, selected[["p_target","p_stop","p_expiry"]].to_numpy())
    losses = {}
    for target in ("terminal","mfe","mae","one_share_net"):
        response = selected.scenario_net if target=="one_share_net" else selected[target]
        estimate = selected[f"estimate_{target}"]
        available = response.notna() & selected.admitted
        s = selected.loc[available, "session"]
        losses[target] = dict(rows=int(available.sum()), dates=s.nunique(),
                             mae=mean((estimate[available]-response[available]).abs().groupby(s).mean()),
                             zero_mae=mean(response[available].abs().groupby(s).mean()))
    rank_data = selected.loc[selected.admitted].assign(target=selected.loc[selected.admitted,"conservative_return"])
    rankers = {name: ranking(rank_data, name)[0]
               for name in ("estimate_terminal","p_target","expected_net_pct","factor","atr_rank")}
    counts = selected.event.value_counts().to_dict()
    policy_counts = full.groupby("policy").event.value_counts().unstack(fill_value=0).to_dict(orient="index")
    primary = next(row for row in curve if row["coverage_target"]==.1)
    return dict(primary_policy=str(selected.policy.iloc[0]), final_slots=len(dates), key_count=len(selected),
        origin_dates=selected.session.nunique(), absent_origin_slots=len(set(dates)-set(selected.session)),
        event_counts=counts, policy_event_counts=policy_counts, coverage=curve, classification=model, estimates=losses,
        ranking=rankers, calibration_assessment="Competing probabilities are conditional on resolved unambiguous next-open entries.",
        gate_inputs=primary["model"])

