"""Read a sealed research bundle and emit research-only opportunity plans."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from barriers import levels
from dataset import read
from op_data import FEATURES, KEY
from op_eval import assign
from op_models import empirical_inputs, monotonic_probs, weighted_payoff
from op_replay import leg_cost, planned_size

REQUIRED = [*KEY, "policy", "setup", *FEATURES, "origin_close", "adv20", "value20", "entry_session",
            "planned_end", "crosses_special", "source_sha256", "sector_missing", "support", "resistance"]
SCHEMA = {
    "required": [*KEY, "origin_timestamp","model_sha256","policy","setup","entry_lower_inr","entry_ceiling_inr",
                 "entry_session","stop_inr","stop_pct","target_inr","target_pct","alternative_target_inr",
                 "max_holding_sessions","expiry_session","p_target","p_stop","p_expiry","expected_net_inr",
                 "expected_net_pct","cost_estimate_inr","quantity","planned_risk_inr","gross_reward_risk",
                 "net_reward_risk","calibration","uncertainty","status","replay_eligible","rejection_reasons"],
    "units": {"stop_pct": "fraction", "target_pct":"fraction", "expected_net_pct":"fraction",
              "planned_risk_inr":"INR", "probabilities":"conditional on resolved unambiguous cases"},
    "status_values": ["NO TRADE", "RESEARCH REPLAY ONLY"],
}


def plans(bundle, features, pin):
    calibrated = bundle.get("name") == "h5_conditional_logit"
    if calibrated:
        features = features.loc[features.policy.eq(bundle["policy"])]
    if features.empty or features.duplicated([*KEY,"policy"]).any():
        raise ValueError("Empty or duplicate origin-policy input")
    with threadpool_limits(limits=2):
        p = monotonic_probs(features, bundle["estimator"], bundle["preprocessing"], bundle["temperature"])
        scored = assign(features, p, bundle)
    scored = scored.loc[scored.policy.eq(bundle["policy"])].copy()
    if scored.empty:
        raise ValueError("Chosen research policy is missing from the input")
    _, gross = empirical_inputs(bundle, scored)
    for index, name in enumerate(("gross_hit","gross_stop","gross_expiry")):
        scored[name] = gross[:,index]
    rows = []
    for x in scored.itertuples(index=False):
        gap = min(.035, 1.5*max(-x.negative_volatility20, .002))
        ceiling = x.entry_tick if calibrated else x.origin_close*(1+gap)
        stop, target = map(float, levels(ceiling, x.stop_pct, x.target_pct, .05))
        q, risk = planned_size(ceiling, stop, x.adv20, -x.negative_volatility20)
        valid_levels = np.isfinite(stop) and np.isfinite(target)
        if bool(x.crosses_special):
            q, risk = 0, 0.
        net = cost = gross_rr = net_rr = None
        per_share = None
        reasons = []
        if not x.admitted:
            reasons.append("unavailable_levels_or_out_of_training_support")
        if x.crosses_special:
            reasons.append("holding_window_crosses_special_session")
        if not q:
            reasons.append("no_whole_share_within_pre_entry_fee_and_stop_risk_limit")
        if x.admitted and valid_levels:
            q_scenario = q or 1
            ceiling_price = ceiling * q_scenario
            adv, sigma = x.adv20, -x.negative_volatility20
            exit_px = np.maximum(.05, ceiling * (1+np.array([x.gross_hit, x.gross_stop, x.gross_expiry])))
            probabilities = [x.p_target,x.p_stop,x.p_expiry]
            buy = leg_cost(ceiling, q_scenario, "buy", adv, sigma)
            fee = buy+leg_cost(exit_px, q_scenario, "sell", adv, sigma)
            conditional = (exit_px-ceiling)*q_scenario-fee
            amounts = weighted_payoff(np.broadcast_to(probabilities, (2,3)), np.stack((conditional, fee)))
            net_amount, cost = map(float, amounts)
            net = net_amount
            per_share = net_amount/ceiling_price
            gross_rr = (target-ceiling)/(ceiling-stop)
            net_rr = max(0., float(conditional[0]))/abs(float(conditional[1])) if conditional[1] < 0 else None
            if net <= 0:
                reasons.append("nonpositive_conditional_net_expectancy")
        if calibrated:
            q = int(x.eligible_qty)
            risk = float(x.net_loss) if q else 0.
            net = float(x.expected_net) if x.risk_qty else None
            cost = float(x.costs) if x.risk_qty else None
            per_share = float(x.expected_return) if x.risk_qty else None
            net_rr = max(0., x.net_profit)/x.net_loss if x.risk_qty else None
            reasons = [r for r in reasons if r != "nonpositive_conditional_net_expectancy"]
            if not q:
                reasons.append("no_positive_net_size_within_cash_and_risk_limits")
        eligible = bool(not reasons)
        confidence = ([float(x.p_target),float(x.p_stop),float(x.p_expiry)] if x.admitted else [None]*3)
        rows.append(dict(session=x.session, exchange=x.exchange, isin=x.isin, symbol=x.symbol, series=x.series,
            origin_timestamp=f"{x.session}T18:00:00+05:30",
            origin_timestamp_basis="assumed retrospective origin clock", source_sha256=x.source_sha256,
            model_sha256=pin, policy=x.policy, setup=x.setup,
            features=dict(atr14=x.atr14, support_inr=x.support, resistance_inr=x.resistance,
                          relative_volume=x.relative_volume, market_relative=x.market_relative,
                          close_location=x.close_location, sector_missing=bool(x.sector_missing)),
            entry_session=x.entry_session, entry_type="next_regular_open_if_inside_range",
            entry_lower_inr=float(x.origin_close*(1-gap)), entry_ceiling_inr=float(ceiling),
            stop_inr=stop if valid_levels else None, stop_pct=(1-stop/ceiling) if valid_levels else None,
            target_inr=target if valid_levels else None, target_pct=(target/ceiling-1) if valid_levels else None,
            alternative_target_inr=None, max_holding_sessions=int(x.horizon), expiry_session=x.planned_end,
            indicative_at="price_ceiling", expiry_action="close",
            invalidation="Opening gap, changed price basis, special-session window or size/risk failure",
            p_target=confidence[0], p_stop=confidence[1], p_expiry=confidence[2],
            reference_price_inr=float(x.origin_close),
            break_even_probability=float(x.break_even) if calibrated and 0 <= x.break_even <= 1-x.p_expiry else None,
            minimum_viable_qty=int(x.minimum_viable_qty) if calibrated else None,
            risk_limited_qty=int(x.risk_qty) if calibrated else None,
            expected_net_inr=net, expected_net_pct=per_share, expected_net_basis="planned_quantity" if q else ("risk_limit_scenario" if calibrated else "indicative_one_share"),
            cost_estimate_inr=cost, quantity=int(q), planned_risk_inr=float(risk), gross_reward_risk=gross_rr,
            net_reward_risk=net_rr, calibration=bundle["name"] if calibrated else ("chronological_temperature" if bundle["temperature"] else "raw"),
            uncertainty="retrospective_daily_bars; conditional probabilities and indicative tick schedule",
            status="RESEARCH REPLAY ONLY" if eligible else "NO TRADE", replay_eligible=eligible,
            rejection_reasons=reasons))
    sanitized = []
    for record in rows:
        for key, value in record["features"].items():
            if isinstance(value, (float,np.floating)) and not np.isfinite(value):
                record["features"][key] = None
        validate(record)
        sanitized.append(record)
    return sorted(sanitized, key=lambda row: (not row["replay_eligible"],
                  -(row["expected_net_pct"] if row["expected_net_pct"] is not None else -999),
                  -(row["p_target"] if row["p_target"] is not None else -1), row["isin"]))


def validate(row):
    if set(SCHEMA["required"])-row.keys() or row["status"] not in SCHEMA["status_values"]:
        raise ValueError("Opportunity candidate does not match schema")
    p = [row[f"p_{event}"] for event in ("target","stop","expiry")]
    if any(v is not None for v in p) and not (all(v is not None and 0 <= v <= 1. for v in p) and abs(sum(p)-1) < 1e-6):
        raise ValueError("Unavailable or incoherent probability triplet")
    if row["quantity"] < 0 or row["planned_risk_inr"] > 10.0000001:
        raise ValueError("Candidate exceeds the paper risk limit")
    a, b, c = row["stop_inr"], row["entry_ceiling_inr"], row["target_inr"]
    if a is not None and not (0 < a < b < c):
        raise ValueError("Invalid long-only levels")
    json.dumps(row, allow_nan=False)


def persist(rows, destination):
    for key, value in (("candidate_schema.json", SCHEMA), ("candidates.json", rows), ("top_candidates.json", rows[:20])):
        (destination / key).write_text(json.dumps(value, indent=2, allow_nan=False),encoding="utf-8")
    pd.json_normalize(rows).to_csv(destination / "candidates.csv", index=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--destination", type=Path, required=True)
    args = cli.parse_args()
    metadata = read(args.run / "development.json")
    artifact = args.run / "model_bundle.joblib"
    with artifact.open("rb") as file:
        sha = file_digest(file, "sha256").hexdigest()
    if sha != metadata["artifact_sha256"]:
        raise ValueError("Expected the pinned local opportunity model")
    bundle = joblib.load(artifact)
    fields = [*REQUIRED, *bundle["preprocessing"].get("extra", ())]
    scores = plans(bundle, pd.read_parquet(args.features, columns=fields), sha)
    args.destination.mkdir(parents=True, exist_ok=True)
    persist(scores, args.destination)
    print(f"{len(scores)} historical scenario candidates")


if __name__ == "__main__":
    main()


def prospective_h5_records(run, snapshot, sessions, observed_at, now):
    """Prepare an isolated ShadowLedger.record payload after external calendar/lineage approval."""
    from dataset import digest
    from datetime import date
    now, observed = pd.Timestamp(now), pd.Timestamp(observed_at)
    if now.tzinfo is None or observed.tzinfo is None:
        raise ValueError("Timezone-aware evidence required")
    if len(sessions) != 6 or sessions != sorted(set(sessions)):
        raise ValueError("Supply origin and next five verified regular sessions")
    origin, entry = sessions[:2]
    closed = pd.Timestamp(date.fromisoformat(origin), tz="Asia/Kolkata")+pd.Timedelta(hours=15,minutes=30)
    due = pd.Timestamp(date.fromisoformat(entry), tz="Asia/Kolkata")+pd.Timedelta(hours=9,minutes=15)
    if not closed <= observed <= now < due-pd.Timedelta(minutes=15):
        raise ValueError("Outside prospective pre-entry window")
    path = run/"model_bundle.joblib"
    pin = digest(path)
    if pin != read(run/"development.json")["artifact_sha256"]:
        raise ValueError("Unverified model")
    bundle = joblib.load(path)
    if bundle.get("name") != "h5_conditional_logit":
        raise ValueError("Expected calibrated H5 bundle")
    if bundle["preprocessing"].get("extra"):
        raise ValueError("Experimental features are excluded from prospective forecasts")
    sha = digest(snapshot)
    features = pd.read_parquet(snapshot, columns=REQUIRED)
    f = features.loc[features.policy.eq("h5_3_2")]
    if (f.empty or not (f.session.eq(origin) & f.entry_session.eq(entry) & f.planned_end.eq(sessions[-1])
            & f.horizon.eq(5) & np.isclose(f.target_pct,.03) & np.isclose(f.stop_pct,.02)).all()
            or f["isin"].duplicated().any() or digest(snapshot) != sha):
        raise ValueError("Input clock, policy or identity mismatch")
    batch = dict(input_sha256=sha, model_sha256=pin, observed_at=observed.isoformat(), sessions=sessions)
    records = []
    for row in plans(bundle, f, pin):
        row.update(origin_timestamp=observed.isoformat(), origin_timestamp_basis="verified snapshot observation",
                   uncertainty="prospective research only, conditional outcomes and indicative tick",
                   paper_only=True, live_orders=False)
        records.append(dict(model_id=pin, target="h5_3_2", instrument=row["exchange"]+":"+row["isin"],
                            data_asof=closed.isoformat(), entry_due=due.isoformat(),
                            source_version=row["source_sha256"], input_sha256=sha, body=row))
    return records, batch

