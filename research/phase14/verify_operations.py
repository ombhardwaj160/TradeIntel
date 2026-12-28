"""Read-only cohort and freeze checks. The caller separately captures task XML status."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

import os
from acquire import HERE, WORK, digest, put, read
from supplement import setup

RUNTIME = Path(os.environ.get('TRADEINTEL_RUNTIME', str(HERE.parents[1] / 'runtime')))
IST = timezone(timedelta(hours=5,minutes=30))


def monday_rows(path, table, condition, prefix):
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as conn:
        return conn.execute(f"""SELECT p.id,p.created_at,p.body,o.prediction_id FROM {table} p
            LEFT JOIN outcomes o ON p.id=o.prediction_id WHERE p.{condition} LIKE ?""",(prefix+'%',)).fetchall()


def main():
    job=setup()
    manifest=read(RUNTIME/'daily'/'frozen_evaluation.json')
    models=read(RUNTIME/'phase6'/'LATEST_RESEARCH.json')
    pins={path:pin for value in manifest['models'].values() for path,pin in value['native_files'].items()}
    artifacts=[*models['models'].values(),*models['controls'].values()]
    pins.update({row['path']:row['sha256'] for row in artifacts})
    incumbent=RUNTIME/'phase3'/'challengers'/'alpha_1d_20261129T040637_29332d'
    pins.update({str(incumbent/path):pin for path,pin in read(incumbent/'integrity.json').items()})
    assert len(pins)==116
    assert all(digest(path)==pin for path,pin in pins.items())
    assert not manifest['automatic_promotion'] and not manifest['live_orders']
    direction=monday_rows(RUNTIME/'phase6'/'shadow.sqlite3','predictions','entry_due','2026-12-07')
    profit=monday_rows(RUNTIME/'phase4'/'selective_forward.sqlite3','forecasts','data_asof','2026-12-04')
    cutoff=datetime(2026,12,7,9,tzinfo=IST)
    snapshots={}
    for ident,created,raw,outcome in direction+profit:
        stamp=datetime.fromisoformat(created)
        assert stamp.tzinfo is not None and stamp.astimezone(IST)<cutoff and outcome is None
        row=json.loads(raw)
        if row.get('entry_due'):
            assert datetime.fromisoformat(row['entry_due']).astimezone(IST).date()==cutoff.date()
        path,pin=row['input_snapshot_path'],row['input_snapshot_sha256']
        assert snapshots.setdefault(path,pin)==pin
    assert len(direction)==9582 and len(profit)==3984
    assert len({r[0] for r in direction+profit})==13566
    assert all(digest(path)==pin for path,pin in snapshots.items())
    model_pin=digest(WORK/'phase11'/'V3_MODEL_PROTOCOL.json')
    assert model_pin=='97a08eea71a63e9acb8d1e06044e4e80d388d76c8b4ec6db01cc74e43fdcd942'
    plan=read(WORK/'phase12'/'PROSPECTIVE_VALIDATION_PROTOCOL.json')
    v2=Path(read(WORK/'sunday_20261206'/'PROSPECTIVE_V2_RANKER_DRAFT.json')['code_and_artifact']['artifact'])
    assert digest(v2)==plan['frozen_artifact_sha256']['v2_ranker']
    assert digest(v2.with_name('transform.json'))==plan['frozen_artifact_sha256']['v2_transform']
    assert plan['status']=='DRAFT_BLOCKED' and not plan['sessions'] and not plan['approval']
    latest=read(RUNTIME/'phase7'/'latest.json')
    assert digest(RUNTIME/'phase7'/latest['report'])==latest['sha256']
    summary=read(RUNTIME/'phase7'/latest['report'])
    checkpoint_path=max((RUNTIME/'daily'/'checkpoints').glob('daily_*.json'),key=lambda p:p.stat().st_mtime)
    checkpoint=read(checkpoint_path)
    config=read(RUNTIME/'daily'/'config.json')
    put(HERE/'PRESERVATION_CHECK.json',dict(
        monday=dict(direction_and_controls=len(direction),profit=len(profit),unique=13566,
                    before_cutoff=13566,submitted_outcomes=0,snapshots_sha256_verified=len(snapshots)),
        frozen_artifacts_verified=len(pins),v3_protocol_sha256=model_pin,
        prospective=dict(plan_sha256=digest(WORK/'phase12'/'PROSPECTIVE_VALIDATION_PROTOCOL.json'),
            evaluator_sha256=digest(WORK/'phase12'/'prospective_compare.py'),v2_artifacts_match=True,
            status=plan['status']),
        scheduler_checkpoint=dict(id=checkpoint.get('id'),status=checkpoint.get('status'),
            frozen=checkpoint.get('steps',{}).get('frozen_models')),
        adaptive=dict(eligibility=summary['research_eligibility'],memory=summary['memory'],
                      resolution=summary['daily_resolution'],drift_alerts=summary['drift_alerts'],
                      live_orders=summary['live_orders'],training=summary['training'],
                      config={k:config[k] for k in ('minimum_challenger_sessions','minimum_challenger_rows',
                         'minimum_new_sessions_between_trials','maximum_unhelpful_trials','automatic_promotion','live_orders')}),
        writes_to_production=0, job=job.status()))
    print(f'Verified {len(direction)+len(profit)} unique pre-cutoff forecasts, {len(snapshots)} snapshots and {len(pins)} frozen artifacts')


if __name__=='__main__':
    main()
