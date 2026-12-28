"""Read-only projection of independently verified forward ledgers."""
from collections import Counter
from contextlib import closing, ExitStack
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
import time as clock
from zoneinfo import ZoneInfo

from src.intelligence.daily.research import eligible
from src.intelligence.reliability import POLICY
from src.intelligence.p7_learning_monitor import monitor, ranking_assessments
from src.intelligence.p7_learning_native import native_queries, native_record

IST = ZoneInfo("Asia/Kolkata")
ROW_CAP = 200_000
HEX = re.compile(r"[0-9a-f]{64}")
DIRECTION = "phase6"
SELECTIVE = "phase4"
INCUMBENT = "frozen_alpha_1d_20261129T040637_29332d"
TRACKED = ("market_ret5", "sector_ret5", "ret5", "vol20", "rvol20", "breadth_advancers")


def encode(body):
    return json.dumps(body, sort_keys=True, allow_nan=False)


def digest(raw):
    return sha256(raw.encode()).hexdigest()


def instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timezone-aware evidence required")
    return stamp


def checked(body, checksum):
    if digest(body) != checksum:
        raise ValueError("evidence checksum mismatch")
    return json.loads(body)


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)


def finite(value):
    return value if isinstance(value, (int, float)) and isfinite(value) else None


def candidate(row, as_of, session):
    origin, created = instant(row["data_asof"]), instant(row["created_at"])
    checksum_base = row["body"] if row["ledger"] == DIRECTION else row["id"] + row["created_at"] + row["body"]
    if digest(checksum_base) != row["sha256"]:
        raise ValueError("prediction checksum mismatch")
    body = json.loads(row["body"])
    due = instant(row["entry_due"] or body["entry_due"])
    day = origin.astimezone(IST).date()
    if not origin <= created < due or created > as_of or day > session:
        raise ValueError("prediction outside the forward evidence window")
    if row["ledger"] == DIRECTION and body["input_snapshot_sha256"] != row["input_sha256"]:
        raise ValueError("inconsistent input vintage")
    p = finite(body["p_up"] if row["ledger"] == DIRECTION else body["p_profit"])
    if p is None or not 0 <= p <= 1:
        raise ValueError("invalid probability")
    return body, day, due, p


def official_days(proof, observed, horizon, day, entry):
    official = proof["official"]
    evidence = official["independent_evidence"]
    if proof["accepted"] is not True or official["accepted"] is not True or len(evidence) != horizon + 1:
        raise ValueError("incomplete independent outcome proof")
    days = [date.fromisoformat(item["session"]) for item in evidence]
    if days != sorted(set(days)) or days[:2] != [day, entry]:
        raise ValueError("independent proof does not match prediction sessions")
    for item in evidence:
        if (item.get("price_basis") != "as_traded" or not HEX.fullmatch(item["sha256"])
                or not item["source"].startswith("https://nsearchives.nseindia.com/")
                or instant(item["first_observed_at"]) > observed):
            raise ValueError("independent source invalid or unavailable at observation")
    return days, [item["sha256"] for item in evidence]


def outcome(row, body, day, due, as_of, session):
    observed = instant(row["observed_at"])
    if observed > as_of:
        return None
    if row["ledger"] == DIRECTION:
        result = checked(row["outcome"], row["outcome_sha"])
        proof = result["verification"]
        if result["event_session"] != proof["official"]["independent_evidence"][-1]["session"]:
            raise ValueError("direction event date differs from proof")
        if row["target"] in ("sector_relative_1", "market_relative_1") and not result.get("reference_verification"):
            raise ValueError("missing independent relative benchmark")
    else:
        result = json.loads(row["outcome"])
        if result.get("reconciliation_policy") != POLICY or result.get("verification_id") != row["verification_id"]:
            return None
        if row["verification_sha"] != row["verification_id"] or instant(row["verified_at"]) > observed:
            raise ValueError("verification integrity or observation order failed")
        proof = checked(row["proof"], row["verification_sha"])
        if (proof["original_version"] != body["source_version"] or proof["updated_version"] != row["outcome_version"]
                or proof.get("prediction_sha256", row["sha256"]) != row["sha256"]):
            raise ValueError("reconciliation refers to a different prediction vintage")
    days, checksums = official_days(proof, observed, row["horizon"], day, due.astimezone(IST).date())
    maturity = datetime.combine(days[-1] + timedelta(days=1), time(8), IST)
    if days[-1] > session or observed < maturity:
        return None
    if row["ledger"] == DIRECTION and not maturity <= instant(body["label_end"]) <= observed:
        return None
    if row["ledger"] == SELECTIVE and not due <= instant(result["event_end"]) <= observed:
        return None
    return result, checksums, str(days[-1])


class Snapshots:
    def __init__(self, root):
        self.root = root.resolve()
        self.cache = {}

    def get(self, body, row):
        name, checksum = body.get("input_snapshot_path"), body.get("input_snapshot_sha256")
        if not name or not checksum:
            return {}, False
        path = Path(name).resolve()
        allowed = (self.root / "phase6/inputs", self.root / "daily/inputs")
        if not any(path.is_relative_to(base) for base in allowed) or not HEX.fullmatch(checksum):
            raise ValueError("unexpected frozen snapshot path or checksum")
        key = path, checksum
        if key not in self.cache:
            if len(self.cache) >= 128 or not path.is_file() or path.stat().st_size > 25_000_000:
                raise ValueError("frozen snapshot unavailable within read budget")
            import pandas as pd
            with path.open("rb") as stream:
                if sha256(stream.read()).hexdigest() != checksum:
                    raise ValueError("frozen snapshot checksum mismatch")
            frame = pd.read_parquet(path)
            optional = [name for name in (*TRACKED,"source_version") if name in frame]
            frame = frame[["instrument", "origin_time"] + optional]
            self.cache[key] = frame.set_index("instrument", verify_integrity=True).to_dict("index")
        values = self.cache[key].get(row["instrument"])
        if values is None or values["origin_time"] != instant(row["data_asof"]):
            raise ValueError("snapshot row differs from prediction origin")
        if "source_version" in values and values["source_version"] != (row.get("source_version") or body["source_version"]):
            raise ValueError("snapshot row differs from prediction source version")
        return {name: finite(values.get(name)) for name in TRACKED}, True


DIRECTION_QUERY = """
SELECT 'phase6' ledger,p.*,o.body outcome,o.observed_at,o.source_version outcome_version,
       o.sha256 outcome_sha
FROM predictions p LEFT JOIN outcomes o ON o.prediction_id=p.id
WHERE substr(p.data_asof,1,10) BETWEEN ? AND ?
ORDER BY p.data_asof DESC,p.id LIMIT ?
"""
SELECTIVE_QUERY = """
SELECT 'phase4' ledger,f.*,NULL entry_due,'profit' target,o.body outcome,o.observed_at,
       o.source_version outcome_version,v.body proof,v.sha256 verification_sha,
       v.id verification_id,v.created_at verified_at
FROM forecasts f JOIN outcomes o ON o.prediction_id=f.id
JOIN verified_reconciliations v ON v.prediction_id=f.id
   AND v.id=CASE WHEN json_valid(o.body) THEN json_extract(o.body,'$.verification_id') END
WHERE substr(f.data_asof,1,10) BETWEEN ? AND ?
ORDER BY f.data_asof DESC,f.id LIMIT ?
"""


def scan(root, session, as_of, deadline, status):
    snapshots = Snapshots(root)
    lower = str(session - timedelta(days=430))
    queries = (("phase4/selective_forward.sqlite3", "phase4/selective_forward.sqlite3", SELECTIVE_QUERY),
               ("phase6/shadow.sqlite3", "phase6/shadow.sqlite3", DIRECTION_QUERY), *native_queries())
    for name, filename, query in queries:
        path = root / filename
        if not path.exists():
            status[name]["missing_ledger"] += 1
            continue
        stats = status[name]
        try:
            with ExitStack() as contexts:
                source = contexts.enter_context(closing(readonly(path)))
                archive = contexts.enter_context(closing(readonly(root / "intelligence/research.sqlite3"))) if name == "legacy_profit" and (root / "intelligence/research.sqlite3").exists() else None
                source.row_factory = sqlite3.Row
                source.set_progress_handler(lambda: int(clock.monotonic() >= deadline), 2_000)
                # A count over the same read transaction gives exact remaining work even at the row cap.
                source.execute("BEGIN")
                count_query = "SELECT count(*) FROM (" + query.split("ORDER BY")[0] + ")"
                stats["matching_rows"] = source.execute(count_query,(lower,str(session))).fetchone()[0]
                for index, raw in enumerate(source.execute(query, (lower, str(session), ROW_CAP + 1))):
                    if clock.monotonic() >= deadline or index == ROW_CAP:
                        stats["truncated"] += 1
                        break
                    row = dict(raw)
                    stats["scanned"] += 1
                    try:
                        if name != filename:
                            if name == "legacy_profit" and archive is None:
                                raise ValueError("native archive unavailable for vintage verification")
                            record = native_record(row,name,as_of,session,archive)
                            if record is not None:
                                yield record
                            else:
                                stats["pending_or_unverified"] += 1
                            continue
                        body, day, due, p = candidate(row, as_of, session)
                        row["horizon"] = int(row["horizon"] if row["ledger"] == SELECTIVE else body["horizon"])
                        if not 1 <= row["horizon"] <= 60:
                            raise ValueError("unsupported horizon")
                        features, verified_snapshot = snapshots.get(body, row)
                        record = dict(ledger=row["ledger"], prediction_id=row["id"], model=row["model_id"],
                                      target=row["target"], instrument=row["instrument"], day=str(day), **{
                                          "origin":row["data_asof"], "created_at":row["created_at"],
                                          "source_version":row["source_version"] if row["ledger"] == DIRECTION else body["source_version"],
                                          "model_integrity":body.get("artifact_sha256") or body.get("model_integrity"),
                                          "feature_version":body.get("feature_version"),
                                          "input_snapshot_sha256":body.get("input_snapshot_sha256"),
                                          "input_snapshot_verified":verified_snapshot,
                                          "sector":body.get("sector"), "regime":body.get("regime"),
                                          "volatility":features.get("vol20"), "news_events":body.get("news_events"),
                                          "quality_flags":{name:body.get(name) for name in ("missing_sector_context","drift_fraction")},
                                          "features":features, "probability":p,
                                          "confidence": max(p, 1-p) if row["target"] != "friction_1" else max(p,body["p_down"],body["p_within_friction"]),
                                          "original":body, "horizon":row["horizon"]})
                    except (KeyError, ValueError, TypeError, OSError) as error:
                        stats["rejected_prediction"] += 1
                        stats[str(error)[:100]] += 1
                        continue
                    try:
                        verified = outcome(row, body, day, due, as_of, session) if row["outcome"] else None
                        if verified:
                            result, proof, label_session = verified
                            truth = result["label"] if row["ledger"] == DIRECTION else result["profit"]
                            if truth not in ((-1,0,1) if row["target"] == "friction_1" else (0,1)):
                                raise ValueError("invalid observed class")
                            predicted = body["raw_class"] if row["ledger"] == DIRECTION else int(p >= .5)
                            if row["target"] == "friction_1":
                                brier = sum((q - (truth == label))**2 for label,q in
                                            ((1,p),(-1,body["p_down"]),(0,body["p_within_friction"])))
                            else:
                                brier = (p-truth)**2
                            record.update(outcome=result, evidence_tier="official_reconciliation", official_sha256=proof, observed_at=row["observed_at"], label_session=label_session,
                                          outcome_source_version=row["outcome_version"], actual=truth, predicted=predicted,
                                          class_error=int(predicted != truth), brier=brier,
                                          realized_return=finite(result.get("actual_target_return_pct", result.get("net_return_pct"))),
                                          execution=result.get("execution_scenario", result if row["ledger"]==SELECTIVE else None))
                        else:
                            stats["pending_or_unverified"] += 1
                    except (KeyError, ValueError, TypeError) as error:
                        stats["rejected_outcome"] += 1
                        stats[str(error)[:100]] += 1
                    if "outcome" not in record:
                        record["original"] = {key: body[key] for key in ("decision",) if key in body}
                    yield record
        except sqlite3.OperationalError as error:
            stats["source_error"] += 1
            stats[str(error)[:100]] += 1
        finally:
            if "matching_rows" in stats:
                stats["unprocessed"] = stats["matching_rows"] - stats["scanned"]


SCHEMA = """
CREATE TABLE IF NOT EXISTS mistake_memory(
    ledger TEXT NOT NULL, prediction_id TEXT NOT NULL, day TEXT NOT NULL,
    observed_at TEXT NOT NULL, model TEXT NOT NULL, target TEXT NOT NULL, body TEXT NOT NULL,
    sha256 TEXT NOT NULL, PRIMARY KEY(ledger,prediction_id)
);
CREATE INDEX IF NOT EXISTS memory_day ON mistake_memory(day);
CREATE TABLE IF NOT EXISTS ranking_assessments(
    ledger TEXT NOT NULL, prediction_id TEXT NOT NULL, cohort_sha256 TEXT NOT NULL, body TEXT NOT NULL,
    sha256 TEXT NOT NULL, PRIMARY KEY(ledger,prediction_id,cohort_sha256)
);
CREATE TABLE IF NOT EXISTS research_registry(
    hypothesis_id TEXT NOT NULL, evidence_through TEXT NOT NULL, body TEXT NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY(hypothesis_id,evidence_through,sha256)
);
"""


def immutable(connection):
    connection.executescript(SCHEMA)
    for table in ("mistake_memory", "ranking_assessments", "research_registry"):
        for operation in ("UPDATE", "DELETE"):
            connection.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{operation} BEFORE {operation} "
                               f"ON {table} BEGIN SELECT RAISE(ABORT,'immutable learning evidence'); END")


def policy(root, rows):
    def load(path):
        return json.loads((root / path).read_text(encoding="utf-8-sig"))
    try:
        config = load("daily/config.json")
        manifest = load("daily/frozen_evaluation.json")
        model = manifest["models"]["1"]["report"]["id"]
        state_path = root / "daily/challenger_state.json"
        previous = load("daily/challenger_state.json") if state_path.exists() else {}
        budget = load("phase6/FIT_BUDGET.json")
        verified = [dict(data_asof=r["day"]) for r in rows if r["ledger"] == SELECTIVE and r["model"] == model
                    and r["horizon"] == 1 and r["input_snapshot_verified"] and "outcome" in r
                    and not (r["day"].startswith("2026-12") or r["label_session"].startswith("2026-12"))]
        allowed, reason = eligible(verified, config, previous)
        return dict(eligible_for_registered_daily_protocol=allowed, reason=reason, model=model,
                    independent_origins=len({r["data_asof"] for r in verified}), observed_outcomes=len(verified),
                    required_origins=config["minimum_challenger_sessions"], required_outcomes=config["minimum_challenger_rows"],
                    minimum_new_origins=config["minimum_new_sessions_between_trials"],
                    maximum_unhelpful_trials=config["maximum_unhelpful_trials"],
                    unhelpful_trials=previous.get("unhelpful",0), last_origin=previous.get("last_origin"),
                    phase6_remaining_fits=budget["remaining_fits"], cpu_threads=config["threads"],
                    maximum_workflow_seconds=config["maximum_seconds"], trained=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(eligible_for_registered_daily_protocol=False, trained=False,
                    reason=f"Registered policy or state unavailable: {error}")


def daily(runtime, session, *, output_root=None, as_of=None, deadline=None):
    root = Path(runtime)
    session = date.fromisoformat(str(session))
    as_of = instant(as_of) if isinstance(as_of, str) else (as_of or datetime.now(timezone.utc))
    if as_of.tzinfo is None or session > as_of.astimezone(IST).date():
        raise ValueError("as_of must be aware and cover the requested session")
    deadline = min(deadline if deadline is not None else float("inf"), clock.monotonic()+90)
    official_sources = ("phase6/shadow.sqlite3", "phase4/selective_forward.sqlite3")
    status = {name:Counter() for name in (*official_sources, *(q[0] for q in native_queries()))}
    rows = list(scan(root, session, as_of, deadline, status))
    mature = [row for row in rows if "outcome" in row]
    official_rows = [row for row in rows if row["ledger"] in (DIRECTION,SELECTIVE)]
    monitoring, hypotheses = monitor(official_rows, INCUMBENT)
    monitoring["native_diagnostics"] = monitor([row for row in rows if row["ledger"] not in (DIRECTION,SELECTIVE)],INCUMBENT)[0]["groups"]
    eligibility = policy(root, rows)
    complete = not any(status[name]["source_error"] or status[name]["truncated"] or status[name]["missing_ledger"]
                       for name in official_sources)
    if not complete:
        eligibility.update(eligible_for_registered_daily_protocol=False, reason="Evidence scan incomplete")
    destination = Path(output_root) if output_root is not None else root / "phase7"
    destination.mkdir(parents=True, exist_ok=True)
    inserted = 0
    with closing(sqlite3.connect(destination / "learning.sqlite3", timeout=5)) as connection, connection:
        immutable(connection)
        connection.execute("BEGIN IMMEDIATE")
        for row in mature:
            payload = encode(row)
            checksum = digest(payload)
            existing = connection.execute("SELECT sha256 FROM mistake_memory WHERE ledger=? AND prediction_id=?",
                                          (row["ledger"],row["prediction_id"])).fetchone()
            if existing:
                if checksum != existing[0]:
                    raise ValueError(f"Frozen mistake record differs for {row['prediction_id']}")
                continue
            connection.execute("INSERT INTO mistake_memory VALUES(?,?,?,?,?,?,?,?)",
                               (row["ledger"],row["prediction_id"],row["day"],row["observed_at"],
                                row["model"],row["target"],payload,checksum))
            inserted += 1
        if complete:
            for group, ids, ranks in ranking_assessments(mature):
                cohort = digest(encode([group,ids]))
                for ident, (predicted,actual,error) in zip(ids,ranks):
                    payload = encode(dict(model=group[1],target=group[2],day=group[3],cohort_rows=len(ids),
                                          predicted_percentile=predicted,actual_percentile=actual,
                                          absolute_percentile_error=error))
                    connection.execute("INSERT OR IGNORE INTO ranking_assessments VALUES(?,?,?,?,?)",
                                       (group[0],ident,cohort,payload,digest(payload)))
            for hypothesis in hypotheses:
                item = dict(hypothesis, status="registered_proposal", approval_required=True,
                            protocol=eligibility, automatic_promotion=False)
                payload = encode(item)
                connection.execute("INSERT OR IGNORE INTO research_registry VALUES(?,?,?,?)",
                                   (item["id"],str(session),payload,digest(payload)))
    native_complete = not any(status[q[0]]["source_error"] or status[q[0]]["truncated"] or status[q[0]]["missing_ledger"]
                              for q in native_queries())
    return dict(as_of=as_of.isoformat(), session=str(session), complete=complete,
                native_diagnostics_complete=native_complete, appended=inserted,
                inspected_predictions=len(rows), matured_predictions=len(mature),
                matured_origins=len({row["day"] for row in mature}), sources=status,
                evidence_by_ledger={name: dict(outcomes=sum(row["ledger"]==name for row in mature),
                                               origins=len({row["day"] for row in mature if row["ledger"]==name}))
                                    for name in (DIRECTION,SELECTIVE,*(q[0] for q in native_queries()))},
                eligibility=eligibility, monitoring=monitoring, hypotheses=hypotheses if complete else [],
                automatic_promotion=False, live_orders=False)
