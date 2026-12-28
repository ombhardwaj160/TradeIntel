"""Regression tests for maturity, preservation and bounded Stage D reporting."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import sqlite3

import pytest

from src.intelligence import p7_learning as learning
from src.intelligence.p7_learning_monitor import compare_windows, paired


def write_direction(root, rows):
    from src.intelligence.direction_shadow import ShadowLedger
    path = root / "phase6" / "shadow.sqlite3"
    ledger = ShadowLedger(path)
    with ledger.connect() as connection:
        for instrument, observed in rows:
            origin = "2026-11-27T10:00:00+00:00"
            due = "2026-11-30T03:45:00+00:00"
            maturity = "2026-12-01T02:30:00+00:00"
            body = learning.encode(dict(input_snapshot_sha256="a"*64, p_up=.8, raw_class=1,
                                        decision="UNCERTAIN", horizon=1, label_end=maturity))
            connection.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                               (instrument,"candidate","close_1",instrument,origin,due,origin,
                                "source-a","a"*64,body,learning.digest(body)))
            evidence = [dict(session=d, source="https://nsearchives.nseindia.com/report",
                             first_observed_at=f"{d}T16:00:00+00:00", sha256="b"*64, price_basis="as_traded")
                        for d in ("2026-11-27","2026-11-30")]
            outcome = learning.encode(dict(event_session="2026-11-30", actual_target_return_pct=-1,
                                           label=0, verification=dict(accepted=True,
                                           official=dict(accepted=True,independent_evidence=evidence))))
            if observed:
                connection.execute("INSERT INTO outcomes VALUES(?,?,?,?,?)",
                                   (instrument,observed,"source-b",outcome,learning.digest(outcome)))
    return path


def write_empty_profit(root):
    path = root / "phase4" / "selective_forward.sqlite3"
    path.parent.mkdir()
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE forecasts(id,model_id,instrument,data_asof,created_at,horizon,body,sha256);
            CREATE TABLE outcomes(prediction_id,observed_at,body,source_version);
            CREATE TABLE verified_reconciliations(id,prediction_id,created_at,body,sha256);
        """)


def test_maturity_checks_preservation_and_retry(tmp_path):
    source = write_direction(tmp_path, [
        ("A","2026-12-01T03:00:00+00:00"),
        ("B","2026-12-01T02:29:59+00:00"),
        ("C","2026-12-02T04:00:00+00:00"),
        ("D",None),
    ])
    write_empty_profit(tmp_path)
    original = sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "output"
    kwargs = dict(output_root=output, as_of="2026-12-01T03:00:01+00:00")
    report = learning.daily(tmp_path,"2026-12-01",**kwargs)
    assert report["appended"] == report["matured_predictions"] == 1
    assert report["sources"]["phase6/shadow.sqlite3"]["pending_or_unverified"] == 3
    assert learning.daily(tmp_path,"2026-12-01",**kwargs)["appended"] == 0
    assert sha256(source.read_bytes()).hexdigest() == original
    with sqlite3.connect(output / "learning.sqlite3") as connection:
        stored = connection.execute("SELECT body,sha256 FROM mistake_memory").fetchone()
        assert learning.digest(stored[0]) == stored[1]
        row = json.loads(stored[0])
        assert row["prediction_id"] == "A"
        assert row["class_error"] == 1
        assert row["brier"] == pytest.approx(.64)
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("UPDATE mistake_memory SET body='{}'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM mistake_memory")
    assert not report["eligibility"]["trained"]
    assert not report["automatic_promotion"]


def test_row_cap_remains_visible_and_gate_fails_closed(tmp_path, monkeypatch):
    write_direction(tmp_path,[("A",None),("B",None),("C",None)])
    write_empty_profit(tmp_path)
    monkeypatch.setattr(learning,"ROW_CAP",1)
    report = learning.daily(tmp_path,"2026-12-01",as_of="2026-12-01T03:00:01+00:00")
    assert not report["complete"]
    assert report["sources"]["phase6/shadow.sqlite3"]["unprocessed"] == 2
    assert not report["eligibility"]["eligible_for_registered_daily_protocol"]


def test_policy_uses_existing_cooldown_failed_trial_and_december_gates(tmp_path):
    daily = tmp_path / "daily"
    daily.mkdir()
    (tmp_path / "phase6").mkdir()
    config = dict(minimum_challenger_sessions=120,minimum_challenger_rows=3000,
                  minimum_new_sessions_between_trials=20,maximum_unhelpful_trials=3,
                  threads=2,maximum_seconds=2400)
    (daily / "config.json").write_text(json.dumps(config))
    (daily / "frozen_evaluation.json").write_text('{"models":{"1":{"report":{"id":"model"}}}}')
    (tmp_path / "phase6/FIT_BUDGET.json").write_text('{"remaining_fits":0}')
    from datetime import date, timedelta
    days = [str(date(2026,6,1)+timedelta(days=i)) for i in range(120)]
    records = [dict(day=day,label_session=day,model="model",ledger="phase4",horizon=1,
                    input_snapshot_verified=True,outcome={}) for _ in range(25) for day in days]
    december = [dict(records[0],day="2026-12-02",label_session="2026-12-03")]
    result = learning.policy(tmp_path,records+december)
    assert result["independent_origins"] == 120 and result["observed_outcomes"] == 3000
    assert result["phase6_remaining_fits"] == 0 and not result["trained"]
    state = daily / "challenger_state.json"
    state.write_text(json.dumps(dict(last_origin=days[-10],unhelpful=0)))
    assert "Fewer than 20" in learning.policy(tmp_path,records)["reason"]
    state.write_text(json.dumps(dict(last_origin=days[-10],unhelpful=3)))
    assert "three unhelpful" in learning.policy(tmp_path,records)["reason"]


def test_drift_weights_repeated_dates_and_requires_reference_history():
    early = {f"{i:03}":{"brier":.2} for i in range(30)}
    later = {f"{i:03}":{"brier":.45} for i in range(30,50)}
    assert compare_windows(dict(list(early.items())[:-1]+list(later.items())),("test",)) == []
    alert, = compare_windows(dict(early,**later),("test",))
    assert alert["reference_dates"] == 30
    assert alert["recent_dates"] == 20
    assert alert["change"] == pytest.approx(.25)


def test_pairing_requires_exact_input_and_official_outcome_vintage():
    champion = dict(model="champion", target="close_1", origin="origin", instrument="ticker",
                    input_snapshot_sha256="input",source_version="source",input_snapshot_verified=True,
                    probability=.8,day="day",outcome={},actual=0,official_sha256=["original"],
                    realized_return=-1,brier=.64,original={})
    good = dict(champion,model="good",probability=.2,brier=.04)
    other_source = dict(good,model="other_source",source_version="edited")
    other_truth = dict(good,model="other_truth",official_sha256=["edited"])
    result, _ = paired([champion,good,other_source,other_truth],"champion")
    assert "other_source" not in result
    assert result["good"]["champion_minus_challenger_brier"] == pytest.approx(.60)
    assert result["other_truth"]["matured_pairs"] == 0


def test_native_resolver_observation_is_held_until_next_day(tmp_path):
    from src.intelligence.p7_learning_native import native_record, NATIVE_CLOSE
    from datetime import date
    created, due = "2026-11-28T12:00:00+00:00","2026-11-30T03:45:00+00:00"
    row = dict(id="forecast",model_id="legacy",instrument="NSE:A",data_asof="2026-11-27T10:00:00+00:00",
               entry_due=due,created_at=created, observed_at="2026-11-30T13:12:00+00:00",
               version_observed="2026-11-30T13:00:00+00:00",version_instrument="NSE:A",
               outcome_version="version",horizon=1,
               body='{"expected_close_return": -0.1, "p_target": 0.8}',
               outcome='{"up": true, "close_return_pct": 0.2, "end": "2026-11-30T10:30:00+00:00"}')
    row["sha256"] = learning.digest("".join(str(row[k]) for k in (
        "created_at","model_id","instrument","data_asof","entry_due","horizon","body")))
    early = learning.instant("2026-12-01T02:29:59+00:00")
    late = learning.instant("2026-12-01T02:30:00+00:00")
    day = date(2026,12,1)
    assert native_record(row,NATIVE_CLOSE,early,day,None) is None
    record = native_record(row,NATIVE_CLOSE,late,day,None)
    assert record["class_error"] == 1
    assert record["probability"] is None and record["brier"] is None
    assert record["evidence_tier"] == "native_resolver_diagnostic"


def test_ranking_assessment_is_same_target_and_date():
    from src.intelligence.p7_learning_monitor import ranking_assessments
    rows = [dict(ledger="evidence",target="close_1",model="m",day="2026-12-01",
                 prediction_id=str(i).zfill(2),probability=i/20,realized_return=-i)
            for i in range(20)]
    cohort, = ranking_assessments(rows)
    assert cohort[0] == ("evidence","m","close_1","2026-12-01")
    assert cohort[2][0] == (0,1,1)
    assert list(ranking_assessments([dict(row,day=str(i)) for i,row in enumerate(rows)])) == []
