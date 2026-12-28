"""Date-weighted scorecards, paired diagnostics and descriptive drift."""
from collections import defaultdict
from statistics import mean
import math

REFERENCE_DATES = 60
RECENT_DATES = 20
MIN_REFERENCE = 30
MIN_CROSS_SECTION = 20


def average(data):
    valid = [value for value in data if value is not None]
    return mean(valid) if valid else None


def rates(rows):
    features = sorted({name for r in rows for name in r["features"]})
    base = dict(mean_probability=average(r["probability"] for r in rows),
                predicted_up_rate=average(float(r["probability"] >= .5) for r in rows if r["probability"] is not None),
                missing_input_rate=average(float(not r["input_snapshot_verified"]) for r in rows),
                model_ood_rate=average(float(v > .2) for r in rows
                                       if (v := r["quality_flags"]["drift_fraction"]) is not None))
    probabilities = [r["probability"] for r in rows if r["probability"] is not None]
    for boundary in (.2,.4,.6,.8):
        base[f"probability_cdf:{boundary:g}"] = average(v <= boundary for v in probabilities)
    for name in features:
        values = [r["features"].get(name) for r in rows]
        base["feature_mean:" + name] = average(values)
        base["feature_missing:" + name] = mean(v is None for v in values)
        observed = sorted(v for v in values if v is not None)
        if len(observed) >= MIN_CROSS_SECTION:
            for percentile in (.1,.5,.9):
                index = round((len(observed)-1)*percentile)
                base[f"feature_quantile:{name}:{percentile:g}"] = observed[index]
    regimes = {r["regime"] for r in rows if isinstance(r["regime"],str)}
    if regimes:
        for regime in regimes:
            base["regime:" + regime] = mean(r["regime"] == regime for r in rows)
    mature = [r for r in rows if "outcome" in r]
    if len(mature) >= MIN_CROSS_SECTION:
        base.update(error=average(r["class_error"] for r in mature),
                    brier=average(r["brier"] for r in mature),
                    observed_up_rate=average(r["actual"] == 1 for r in mature if r["actual"] is not None),
                    selected_coverage=mean(r["original"].get("decision") in ("UP","DOWN","BUY") for r in mature),
                    cancelled_execution_rate=average(float(r["execution"].get("status") in ("NO_SIZE","CANCELLED_GAP"))
                                                     for r in mature if r["execution"] and r["execution"].get("status")),
                    average_execution_net_return_pct=average(r["execution"].get("net_return_pct") for r in mature
                                                             if r["execution"]),
                    ranking_spearman=spearman(mature))
        if rows[0]["target"] != "friction_1":
            scorable = [r for r in mature if r["probability"] is not None and r["class_error"] is not None]
            base["up_probability_bias"] = average(r["probability"] - r["actual"] for r in scorable)
            base["confidence_minus_accuracy"] = average(r["confidence"] - (1-r["class_error"]) for r in scorable)
    return base


def ranks(values):
    result = [0.] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end - 1)/2
        start = end
    return result


def rank_pairs(rows):
    result = []
    for row in rows:
        score = row["probability"]
        if score is None:
            score = row["original"].get("expected_close_return")
        actual = row["realized_return"]
        if score is not None and actual is not None:
            result.append((row["prediction_id"], score, actual))
    return result


def spearman(rows):
    pairs = rank_pairs(rows)
    if len(pairs) < MIN_CROSS_SECTION:
        return None
    _, scores, actuals = zip(*pairs)
    x, y = ranks(scores), ranks(actuals)
    try:
        return _correlation(x,y)
    except (ValueError, ArithmeticError):
        return None


def _correlation(x, y):
    from statistics import correlation, StatisticsError
    try:
        return correlation(x,y)
    except StatisticsError:
        return None


def window_metrics(by_day):
    result = {}
    for day in sorted(by_day):
        rows = by_day[day]
        if len(rows) >= MIN_CROSS_SECTION:
            result[day] = rates(rows)
    return result


def compare_windows(days, group):
    fields = sorted({field for r in days.values() for field in r})
    result = []
    for field in fields:
        available = [r[field] for r in days.values() if r.get(field) is not None]
        recent = available[-RECENT_DATES:]
        reference = available[-(RECENT_DATES+REFERENCE_DATES):-RECENT_DATES]
        if len(reference) < MIN_REFERENCE:
            continue
        before, after = mean(reference), mean(recent)
        delta = after - before
        if field.startswith(("feature_mean:","feature_quantile:")):
            sigma = (mean((value-before)**2 for value in reference))**.5
            threshold = max(sigma, .00001)
        else:
            threshold = .10
        if field in ("ranking_spearman","average_execution_net_return_pct"):
            exceeded = delta <= -threshold
        elif field in ("error","brier","missing_input_rate","model_ood_rate","cancelled_execution_rate") or field.startswith("feature_missing:"):
            exceeded = delta >= threshold
        else:
            exceeded = abs(delta) >= threshold
        if exceeded and sum((v-before)*math.copysign(1,delta) >= threshold*.5 for v in recent) >= 14:
            result.append(dict(group=list(group), metric=field, reference_dates=len(reference),
                               recent_dates=len(recent), reference=before, recent=after, change=delta,
                               threshold=threshold, action="Inspect paired vintages and source quality before proposing a fit"))
    return result


def paired(rows, incumbent):
    def key(r):
        return (r["target"],r["origin"],r["instrument"],r["input_snapshot_sha256"],r["source_version"])
    references = {key(r):r for r in rows if r["model"]==incumbent and r["target"]=="close_1"
                  and r["input_snapshot_verified"]}
    daily = defaultdict(lambda: defaultdict(list))
    baselines = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["model"] == incumbent and "outcome" in row and row["target"] == "close_1":
            for name,p in row["original"].get("baseline_probabilities",{}).items():
                baselines[name][row["day"]].append(((p-row["actual"])**2,row["brier"]))
        if row["model"] == incumbent or not row["input_snapshot_verified"]:
            continue
        base = references.get(key(row))
        if not base:
            continue
        disagreement = int((row["probability"] >= .5) != (base["probability"] >= .5))
        gain = None
        if ("outcome" in row and "outcome" in base and row["actual"] == base["actual"]
                and row["official_sha256"] == base["official_sha256"]
                and row["realized_return"] == base["realized_return"]):
            gain = base["brier"] - row["brier"]
        daily[row["model"]][row["day"]].append((disagreement,gain))
    output = {}
    for model, days in sorted(daily.items()):
        mature = [average(gain for _,gain in records) for records in days.values()]
        dated = {day:{"paired_predictions":len(records),
                      "disagreement":mean(d for d,_ in records),
                      "brier_gain":average(g for _,g in records)} for day,records in sorted(days.items())}
        output[model] = dict(independent_prediction_dates=len(days),
                             pairs=sum(len(records) for records in days.values()),
                             disagreement=mean(v["disagreement"] for v in dated.values()),
                             independent_matured_dates=sum(g is not None for g in mature),
                             matured_pairs=sum(g is not None for rs in days.values() for _,g in rs),
                             champion_minus_challenger_brier=average(mature), dates=dated, qualified=False)
    baseline = {name:dict(independent_matured_dates=len(days),
                          champion_minus_baseline_brier=mean(mean(c-b for b,c in records) for records in days.values()))
                for name,days in sorted(baselines.items())}
    return output, baseline


def monitor(rows, incumbent):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        pair = (row["model"], row["target"])
        grouped[pair][row["day"]].append(row)
        if row["sector"] and row["sector"] != "Unclassified":
            grouped[(*pair,"sector",row["sector"])][row["day"]].append(row)
        if isinstance(row["regime"],str):
            grouped[(*pair,"regime",row["regime"])][row["day"]].append(row)
    alerts, summaries, hypotheses = [], [], []
    for group, by_day in sorted(grouped.items()):
        dated = window_metrics(by_day)
        summaries.append(dict(group=list(group), dates=len(by_day), eligible_dates=len(dated),
                              evaluated_dates=sum(r.get("error") is not None for r in dated.values()),
                              date_weighted={field:average(r.get(field) for r in dated.values())
                                             for field in sorted({k for v in dated.values() for k in v})},
                              latest=next(reversed(dated.values()), None)))
        alerts.extend(compare_windows(dated, group))
    pairs, baselines = paired(rows, incumbent)
    for model, pair in pairs.items():
        dated = {day:{"model_disagreement":values["disagreement"]} for day,values in pair["dates"].items()
                 if values["paired_predictions"] >= MIN_CROSS_SECTION}
        alerts.extend(compare_windows(dated,(model,"close_1","paired",incumbent)))
    for alert in alerts[:20]:
        if alert["metric"] not in ("error","brier","up_probability_bias","ranking_spearman","confidence_minus_accuracy"):
            continue
        group = alert["group"]
        hypotheses.append(dict(id=":".join(group+[alert["metric"]]),
                               hypothesis="A prespecified group-specific correction improves paired date-weighted loss on future independent sessions",
                               planned_test="Use new eligible held-out dates and compare paired Brier against the frozen model, price/volume control and unconditional baselines",
                               evidence=alert))
    return dict(groups=summaries, alerts=alerts[:20], additional_alerts=max(0,len(alerts)-20),
                paired_close_1=pairs, incumbent_baselines=baselines,
                thresholds=dict(recent_dates=RECENT_DATES, minimum_reference_dates=MIN_REFERENCE,
                                maximum_reference_dates=REFERENCE_DATES, minimum_rows_per_date=MIN_CROSS_SECTION),
                interpretation="Descriptive screening on equal-weighted dates. Overlapping horizons are descriptive; alerts are not significance tests."), hypotheses


def ranking_assessments(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["ledger"],row["model"],row["target"],row["day"])].append(row)
    for group, group_rows in sorted(groups.items()):
        pairs = sorted(rank_pairs(group_rows))
        if len(pairs) < MIN_CROSS_SECTION:
            continue
        ids, scores, actuals = zip(*pairs)
        if len(set(scores)) < 2 or len(set(actuals)) < 2:
            continue
        predicted = ranks(scores)
        observed = ranks(actuals)
        scale = len(pairs)-1
        yield group, ids, [(x/scale,y/scale,abs(x-y)/scale) for x,y in zip(predicted,observed)]
