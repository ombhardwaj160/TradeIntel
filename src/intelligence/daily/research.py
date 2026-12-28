"""One predeclared challenger; no automatic promotion or final-period retuning."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,sqlite3,uuid
import numpy as np
import pandas as pd
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.selective.data import root as phase4


def eligible(rows,config,previous=None):
    dates=sorted(set(r['data_asof'] for r in rows));previous=previous or {}
    if previous.get('unhelpful',0)>=config['maximum_unhelpful_trials']:return False,'Stopped after three unhelpful trials; a reviewed new protocol is required'
    if len(dates)<config['minimum_challenger_sessions'] or len(rows)<config['minimum_challenger_rows']:return False,'Need at least 120 matured independent sessions and 3,000 observed one-session outcomes'
    if previous.get('last_origin') and sum(d>previous['last_origin'] for d in dates)<config['minimum_new_sessions_between_trials']:return False,'Fewer than 20 new matured sessions since the previous challenger'
    return True,None


def run(config,manifest):
    with sqlite3.connect(phase4()/'selective_forward.sqlite3') as c:
        c.row_factory=sqlite3.Row;rows=[dict(r) for r in c.execute('SELECT f.*,o.body AS outcome FROM forecasts f JOIN outcomes o ON o.prediction_id=f.id WHERE horizon=1 AND model_id=?',(manifest['models']['1']['report']['id'],))]
    # Inspected December forward cohorts remain scorecard evidence only.
    rows=[r for r in rows if not str(r['data_asof']).startswith('2026-12-') and
          not str(json.loads(r['outcome']).get('event_end','')).startswith('2026-12-')]
    state_path=home()/'challenger_state.json';state=json.loads(state_path.read_text()) if state_path.exists() else {};allowed,reason=eligible(rows,config,state)
    if not allowed:return dict(trained=False,reason=reason,automatic_promotion=False)
    # Use only immutable daily feature snapshots attached to these genuine
    # forward origins. No old final panel is used to select another model.
    frames=[];paths={}
    for row in rows:
        body=json.loads(row['body']);path=body.get('input_snapshot_path');digest=body.get('input_snapshot_sha256')
        if path and digest:paths[path]=digest
    for name,digest in paths.items():
        path=Path(name).resolve()
        if not path.is_relative_to((home()/'inputs').resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Recorded challenger input integrity check failed')
        frames.append(pd.read_parquet(path))
    if not frames:return dict(trained=False,reason='No immutable daily input snapshots for the matured cohort')
    f=pd.concat(frames,ignore_index=True);outcomes=pd.DataFrame([dict(instrument=r['instrument'],origin_time=pd.Timestamp(r['data_asof']),truth=json.loads(r['outcome'])['profit'],champion_p=json.loads(r['body'])['p_profit']) for r in rows]);f=f.merge(outcomes,on=['instrument','origin_time'],validate='one_to_one');dates=sorted(f.origin_time.unique())
    if len(dates)<120:return dict(trained=False,reason='Insufficient feature-aligned independent dates')
    test_start=dates[-40];cal_start=dates[-66];train=f[f.origin_time<dates[-72]];cal=f[(f.origin_time>=cal_start)&(f.origin_time<dates[-46])];test=f[f.origin_time>=test_start]
    counts=train.truth.value_counts()
    if len(counts)!=2 or counts.min()<100:return dict(trained=False,reason='Insufficient positive/negative matured training outcomes')
    from src.intelligence.selective.models import ProbabilityModel
    from src.intelligence.engine import bounded_fit
    from src.intelligence.statistics import block_bootstrap_ci
    names=json.loads((Path(manifest['models']['1']['report']['folder'])/'mixture/component_0/state.json').read_text())['processor']['names'];parameters=dict(n_estimators=100,max_depth=3,num_leaves=7,min_child_samples=50,learning_rate=.04,reg_lambda=4.,n_jobs=2)
    fit_frame=bounded_fit(train,75000)
    ident='daily_challenger_'+uuid.uuid4().hex;destination=home()/'challengers'/ident
    model=ProbabilityModel('lightgbm',parameters,names,1).fit(fit_frame,fit_frame.truth)
    model.calibrate(cal,cal.truth);p=model.predict(test).p.to_numpy();gain=(test.champion_p.to_numpy()-test.truth.to_numpy())**2-(p-test.truth.to_numpy())**2;daily=pd.Series(gain,index=test.origin_time).groupby(level=0).mean();interval=block_bootstrap_ci(daily,block=5);helpful=bool(interval.get('available') and interval.get('lower',-1)>0)
    model.save(destination);report=dict(id=ident,created_at=datetime.now(timezone.utc).isoformat(),test_dates=len(daily),training_dates=int(train.origin_time.nunique()),brier_gain_interval=interval,helpful=helpful,qualified=False,automatic_promotion=False,recipe='Fixed 100-tree depth-3 LightGBM challenger, chronological 6-session purge/embargo between fit/calibration/test, once per 20 newly matured dates')
    atomic_json(destination/'report.json',report);atomic_json(state_path,dict(last_origin=max(r['data_asof'] for r in rows),unhelpful=0 if helpful else state.get('unhelpful',0)+1,last_model=ident));return dict(trained=True,report=report)
