"""Projection for historical native resolvers, isolated from official evidence."""
from contextlib import closing
from datetime import datetime, time, timedelta
import json

LEGACY_PROFIT = "legacy_profit"
NATIVE_CLOSE = "native_close"
NATIVE_BARRIER = "native_barrier"


def native_queries():
    native = """
    SELECT p.*,o.body outcome,o.observed_at,o.source_version outcome_version,
           v.observed_at version_observed,v.instrument version_instrument
    FROM research_predictions p JOIN {table} o ON o.prediction_id=p.id
    LEFT JOIN versions v ON v.id=o.source_version
    WHERE substr(p.data_asof,1,10) BETWEEN ? AND ?
    ORDER BY p.data_asof DESC,p.id LIMIT ?
    """
    return (
        (LEGACY_PROFIT, "phase4/selective_forward.sqlite3", """
        SELECT f.*,NULL entry_due,o.body outcome,o.observed_at,o.source_version outcome_version
        FROM forecasts f JOIN outcomes o ON o.prediction_id=f.id
        WHERE substr(f.data_asof,1,10) BETWEEN ? AND ?
          AND CASE WHEN json_valid(o.body) THEN json_extract(o.body,'$.verification_id') END IS NULL
        ORDER BY f.data_asof DESC,f.id LIMIT ?
        """),
        (NATIVE_CLOSE, "intelligence/research.sqlite3", native.format(table="research_close_outcomes")),
        (NATIVE_BARRIER, "intelligence/research.sqlite3", native.format(table="research_outcomes")),
    )


def native_record(row, tier, as_of, session, archive):
    from src.intelligence.p7_learning import IST, digest, finite, instant
    day = instant(row["data_asof"]).astimezone(IST).date()
    created, observed = instant(row["created_at"]), instant(row["observed_at"])
    body, result = json.loads(row["body"]), json.loads(row["outcome"])
    due = instant(row["entry_due"] or body["entry_due"])
    if not instant(row["data_asof"]) <= created < due or observed > as_of:
        return None
    if tier == LEGACY_PROFIT:
        checksum = row["id"] + row["created_at"] + row["body"]
        version = archive.execute("SELECT observed_at,instrument FROM versions WHERE id=?",
                                  (row["outcome_version"],)).fetchone()
        p, target = finite(body["p_profit"]), "profit_1_legacy"
        actual, realized = result["profit"], result.get("net_return_pct")
    else:
        checksum = "".join(str(row[k]) for k in ("created_at","model_id","instrument","data_asof",
                                                 "entry_due","horizon","body"))
        version = (row["version_observed"],row["version_instrument"])
        if tier == NATIVE_CLOSE:
            p, target = None, "close_" + str(row["horizon"]) + "_native"
            actual, realized = int(result["up"]), result["close_return_pct"]
        else:
            p, target = finite(body["p_target"]), "barrier_1_native"
            actual, realized = result["target_before_stop"], result.get("net_return_pct")
    if digest(checksum) != row["sha256"]:
        raise ValueError("legacy prediction checksum mismatch")
    if not version or version[1] != row["instrument"] or not created < instant(version[0]) <= observed:
        raise ValueError("legacy outcome vintage missing or inconsistent")
    if tier != NATIVE_CLOSE and row["horizon"] != 1:
        raise ValueError("multi-session legacy event endpoint does not establish full-horizon maturity")
    event = result.get("end",result.get("event_end"))
    event_end = instant(event) if event else due
    event_day = event_end.astimezone(IST).date()
    if not due <= event_end <= observed or event_day > session:
        return None
    if as_of < datetime.combine(event_day+timedelta(days=1),time(8),IST):
        return None
    if actual not in (0,1,None) or (p is not None and not 0 <= p <= 1):
        raise ValueError("legacy probability or label invalid")
    expected = finite(body.get("expected_close_return"))
    predicted = (int(expected > 0) if expected is not None else None) if tier == NATIVE_CLOSE else (
        int(p >= .5) if p is not None else None)
    return dict(ledger=tier, evidence_tier="native_resolver_diagnostic", prediction_id=row["id"],
                model=row["model_id"], target=target, instrument=row["instrument"], day=str(day),
                origin=row["data_asof"], created_at=row["created_at"], observed_at=row["observed_at"],
                label_session=str(event_day), source_version=body.get("source_version"),
                outcome_source_version=row["outcome_version"], model_integrity=body.get("model_integrity"),
                feature_version=None, input_snapshot_sha256=None,input_snapshot_verified=False,
                sector=body.get("sector"),regime=body.get("regime"),volatility=finite(body.get("volatility")),
                news_events=None,quality_flags=dict(drift_fraction=None,model_ood=body.get("ood")),features={},
                probability=p, confidence=max(p,1-p) if p is not None else None, actual=actual,
                predicted=predicted, class_error=int(predicted!=actual) if actual is not None and predicted is not None else None,
                realized_return=finite(realized), brier=(p-actual)**2 if p is not None and actual is not None else None,
                execution=result if tier != NATIVE_CLOSE else None, original=body, outcome=result,
                horizon=row["horizon"])
