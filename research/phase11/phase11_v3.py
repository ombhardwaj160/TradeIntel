"""Exact approval-gated V3 fitting. Imported preflight contains no estimator fit."""
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd

from acquire_phase11 import APP, HERE, ROOT, SUNDAY
from phase11_metrics import interval, number, ranking_day
from phase11_panel import DESIGN, EXTRA, digest, read, verify, write_json

SEED=11
LIMIT=3600
PROTOCOL=HERE/'V3_MODEL_PROTOCOL.json'
FAMILIES={
    'v3_pairwise':{'class':'XGBRanker','objective':'rank:pairwise','n_estimators':75,'max_depth':3,
                   'learning_rate':.04,'min_child_weight':30,'reg_lambda':8.,'tree_method':'hist','max_bin':64,
                   'lambdarank_pair_method':'topk','lambdarank_num_pair_per_sample':20},
    'v3_listwise':{'class':'XGBRanker','objective':'rank:ndcg','n_estimators':75,'max_depth':3,
                   'learning_rate':.04,'min_child_weight':30,'reg_lambda':8.,'tree_method':'hist','max_bin':64,
                   'lambdarank_pair_method':'topk','lambdarank_num_pair_per_sample':20},
    'v3_pairwise_ablation':{'class':'XGBRanker','objective':'rank:pairwise','n_estimators':75,'max_depth':3,
                            'learning_rate':.04,'min_child_weight':30,'reg_lambda':8.,'tree_method':'hist','max_bin':64,
                            'lambdarank_pair_method':'topk','lambdarank_num_pair_per_sample':20},
    'v3_ridge':{'class':'Ridge','alpha':100.,'solver':'cholesky'},
    'v3_lgbm':{'class':'LGBMRegressor','objective':'huber','alpha':.9,'n_estimators':75,'max_depth':3,
               'num_leaves':7,'learning_rate':.04,'min_child_samples':100,'reg_lambda':8.,'max_bin':63},
    'v3_logistic':{'class':'LogisticRegression','C':.1,'max_iter':300,'solver':'lbfgs','class_weight':'balanced'},
    'v3_downside10':{'class':'LGBMRegressor','objective':'quantile','alpha':.1,'n_estimators':75,'max_depth':3,
                     'num_leaves':7,'learning_rate':.04,'min_child_samples':100,'reg_lambda':8.,'max_bin':63},
}
ABLATE={'relative_volume','volume_confirmation','negative_volatility20','residual_volatility20','liq_quality',
        'vol_price_corr20','vol_expansion','vol_adjusted_reversion','downside_vol20','atr20','volume_consistency',
        'zero_fraction20','value20'}
MAJOR=('numpy','pandas','pyarrow','scikit-learn','xgboost','lightgbm','joblib','threadpoolctl')


def dependencies():
    return {name:version(name) for name in MAJOR}


def dependencies_paths():
    return [HERE/'run_phase11.py',Path(__file__),HERE/'phase11_panel.py',HERE/'phase11_metrics.py',
            APP/'src/intelligence/research_job_guard.py',APP/'src/intelligence/v2_stock_features.py',
            APP/'src/intelligence/phase10_stock.py',SUNDAY/'train_v2.py']


def build(research):
    design=read(DESIGN)
    if research['design_sha256']!=digest(DESIGN):
        raise ValueError('Preregistered design changed')
    days=read(HERE/'NSE_ARCHIVE_SLATE.json')['regular']
    coverage=pd.DataFrame(research['coverage'])
    partitions={}
    for name,minimum in [('train',85),('dev',28),('eval',50)]:
        lo,hi=design[f'v3_{name}_origins']
        g=coverage[coverage.slot.between(lo,hi-1)]
        eligible=g[g.h1_labels.ge(100)]
        feature_coverage=float(eligible.feature_eligible.sum()/max(1,eligible.active_equities.sum()))
        partitions[name]=dict(first_slot=lo,last_slot=hi-1,dates=days[lo:hi],eligible_dates=len(eligible),
                              minimum_eligible_dates=minimum,stock_dates=int(eligible.h1_labels.sum()),
                              feature_coverage=feature_coverage,passes=len(eligible)>=minimum and feature_coverage>=.80)
    fields=read(SUNDAY/'V2_SPEC.json')['features']+EXTRA+['value20']
    spec=dict(id='tradeintel-phase11-v3-seven-fixed-exploratory-fits-v1',
              sealed_at=datetime.now(timezone.utc).isoformat(),ready=all(item['passes'] for item in partitions.values()),
              permitted_data_scope='First retrospective 2023–24 experiment. 0 original release-time vintages. Prior 2022 cohorts are warm-up only. Lab A only.',
              dataset={k:research[k] for k in ('path','sha256','rows','parent_sources','v2','archive_receipt_sha256')},
              evidence=dict(minimum_same_target_stocks=100,design_path=str(DESIGN),design_sha256=digest(DESIGN),
                            partitions=partitions, embargo_slots=21),
              code={str(path):digest(path) for path in dependencies_paths()},versions=dependencies(),
              features=fields, ablation_excluded=sorted(ABLATE),
              feature_definitions='Pinned stock_panel and Phase 11 panel. Fit-only medians with zero fallback, center mean, population SD floored at 1e-8, one missingness flag per feature. Market proxy uses prior admitted EQ rows. No sector, historical cap, future data, or protected outcomes.',
              target='H1 strictly positive for classification. Exact official next regular open to close with continuous identity and previous-close observations. XGB ranking relevance equal within-date quintile 0–4. Quantile is 0.10 downside estimate.',
              models=FAMILIES,max_attempted_fits=len(FAMILIES),seed=SEED,threads=2,job_commit_cap_bytes=4294967296,max_wall_seconds=LIMIT,
              fitting='Single dedicated guarded interpreter. Attempt added and flushed before each fit. XGB groups all have equal weights with stable ordering. Other models use equal weight per date, rescaled to mean one. Class weights from training only. One pass. No calibration, tuning, thresholds picked from dev or retries. All estimators saved only under D: research.',
              multiple_comparisons='Primary ranking two required matched gates, absolute two required MAE gates per point model; use two-sided alpha 0.05/16 per comparison for both 5/10 blocks. Direction threshold fixed at p=0.5; class-balanced logistic probabilities are uncalibrated with descriptive Brier and empirical train prevalence comparator. Secondary listwise, ablation, downside and remaining comparisons descriptive.',
              acceptance=design['screen'],prospective_status='Separate 80-session approval and verified original availability required',
              approval='User must separately approve this exact SHA-256. Prior six V2 fits are exhausted. This protocol cannot change production, paper, scheduler, or any forward prediction.',
              safeguards='No live orders, paid sources, remote commit or automatic model promotion.')
    if PROTOCOL.exists():
        prior=read(PROTOCOL)
        comparable=spec|{'sealed_at':prior['sealed_at']}
        if prior!=comparable:
            if prior['ready']:
                raise ValueError('Existing ready protocol differs; preserve it')
            # A blocked preflight never authorizes fitting. Content-address it first.
            blocked=HERE/f'V3_MODEL_PROTOCOL_BLOCKED_{digest(PROTOCOL)[:16]}.json'
            if not blocked.exists():
                blocked.write_bytes(PROTOCOL.read_bytes())
            write_json(PROTOCOL,spec)
    else:
        write_json(PROTOCOL,spec)
    return digest(PROTOCOL),read(PROTOCOL)['ready']


def approval_check(path):
    pin=digest(PROTOCOL)
    spec=read(PROTOCOL)
    approval=read(path)
    if approval.get('decision')!='APPROVED_EXACT_PHASE11_V3' or approval.get('protocol_sha256')!=pin or not spec['ready']:
        raise ValueError('Explicit approval of the exact ready V3 protocol is required')
    for code,checksum in spec['code'].items():
        verify(code,checksum)
    verify(DESIGN,spec['evidence']['design_sha256'])
    if dependencies()!=spec['versions']:
        raise ValueError('Scientific package versions differ from the sealed protocol')
    data=Path(spec['dataset']['path']).resolve()
    if not data.is_relative_to(ROOT.resolve()):
        raise ValueError('Dataset is outside the isolated research lab')
    verify(data,spec['dataset']['sha256'])
    return spec,pin,data


def event(path, name, status):
    import json
    with path.open('a',encoding='utf-8') as target:
        target.write(json.dumps(dict(model=name,status=status,time=datetime.now(timezone.utc).isoformat()))+'\n')
        target.flush()
        os.fsync(target.fileno())


def score_model(name,model,matrix,kind):
    if kind=='LogisticRegression':
        return model.predict_proba(matrix)[:,1]
    if kind=='LGBMRegressor':
        return model.booster_.predict(matrix,num_threads=2)
    return model.predict(matrix)


def comparison(g, name, scored):
    from sklearn.metrics import roc_auc_score

    group=g.assign(score=scored)
    group['zero_return']=0.
    daily=[]
    for slot,piece in group.groupby('slot',sort=True):
        y=piece.actual_1
        truth=y.gt(0)
        up=piece.score.ge(.5) if name=='v3_logistic' else piece.score.gt(0)
        row=dict(slot=slot,n=len(piece),observed_up=truth.mean(),predicted_up=up.mean(),predicted=piece.score.mean(),actual=y.mean())
        if name in {'v3_ridge','v3_lgbm'}:
            row.update(mae=(piece.score-y).abs().mean(),vs_zero_mae=y.abs().mean()-(piece.score-y).abs().mean(),
                       vs_v2_ridge_mae=(piece.v2_ridge-y).abs().mean()-(piece.score-y).abs().mean())
        if 'pairwise' in name or name=='v3_listwise':
            rank=ranking_day(piece,'score',1)
            row.update(rank,vs_v2_ic=rank['ic']-piece.v2_ranker.corr(y,method='spearman'),
                       vs_lowvol_liq_ic=rank['ic']-piece.signal_low_vol_liquidity.corr(y,method='spearman'))
        if name=='v3_logistic' and truth.nunique()==2:
            row.update(accuracy=up.eq(truth).mean(),balanced_accuracy=(up[truth].mean()+(~up[~truth]).mean())/2,
                       roc_auc=roc_auc_score(truth,piece.score),brier=((piece.score-truth)**2).mean(),
                       accuracy_vs_not_up=up.eq(truth).mean()-(1-truth.mean()))
        if name=='v3_downside10':
            error=y-piece.score
            row.update(pinball=np.maximum(.1*error,-.9*error).mean(),below_prediction=y.lt(piece.score).mean())
        daily.append(row)
    return pd.DataFrame(daily)


def execute(path,job):
    import joblib
    from sklearn.linear_model import LogisticRegression,Ridge
    from lightgbm import LGBMRegressor
    from xgboost import XGBRanker
    from threadpoolctl import threadpool_limits

    approved,pin,parquet=approval_check(path)
    started=time.monotonic()
    target=ROOT/'fits'/pin[:20]
    target.mkdir(parents=True,exist_ok=False)
    watchdog=threading.Timer(LIMIT,os._exit,args=[124])
    watchdog.daemon=True
    watchdog.start()
    sys_path=str(SUNDAY)
    import sys
    sys.path.insert(0,sys_path)
    from train_v2 import preprocess
    try:
        frame=pd.read_parquet(parquet)
        parts={}
        for name,info in approved['evidence']['partitions'].items():
            selected=frame[frame.session.isin(info['dates'])&frame.actual_1.notna()]
            pieces=selected.groupby('slot').actual_1.transform('size').ge(100)
            parts[name]=selected[pieces].copy()
        train=parts['train']
        byday=train.groupby('session',sort=False).actual_1
        weights=1/byday.transform('size')
        weights=weights/weights.mean()
        relevance=np.minimum(4,np.ceil(5*byday.rank(pct=True)).to_numpy()-1)
        prevalence=float(np.average(train.actual_1.gt(0),weights=weights))
        learners={'XGBRanker':XGBRanker,'LGBMRegressor':LGBMRegressor,'Ridge':Ridge,'LogisticRegression':LogisticRegression}
        records=[]
        artifacts={}
        errors={}
        with threadpool_limits(limits=2):
            for name,recipe in approved['models'].items():
                fields=[f for f in approved['features'] if name!='v3_pairwise_ablation' or f not in approved['ablation_excluded']]
                matrix,transform=preprocess(train,parts,fields)
                params=dict(recipe)
                kind=params.pop('class')
                if kind in {'XGBRanker','LGBMRegressor'}:
                    params.update(n_jobs=2,random_state=SEED)
                if kind=='LGBMRegressor':
                    params.update(verbosity=-1,deterministic=True,force_col_wise=True)
                model=learners[kind](**params)
                journal=target/'attempts.jsonl'
                event(journal,name,'started')
                try:
                    if kind=='XGBRanker':
                        model.fit(matrix['train'],relevance,group=byday.size().to_numpy())
                    else:
                        y=train.actual_1.gt(0) if kind=='LogisticRegression' else train.actual_1
                        model.fit(matrix['train'],y,sample_weight=weights)
                except Exception as exc:
                    event(journal,name,'failed')
                    errors[name]=f'{type(exc).__name__}: {exc}'[:240]
                    continue
                event(journal,name,'completed')
                artifact=target/f'{name}.joblib'
                joblib.dump(model,artifact)
                write_json(target/f'{name}_transform.json',dict(fields=fields,**transform))
                artifacts[name]=digest(artifact)
                for part in ('dev','eval'):
                    stats=comparison(parts[part],name,score_model(name,model,matrix[part],kind))
                    summary={k:number(v) for k,v in stats.drop(columns=['slot','n']).mean().items()}
                    tests={}
                    starts=approved['evidence']['partitions'][part]
                    aligned=stats.set_index('slot').reindex(range(starts['first_slot'],starts['last_slot']+1))
                    for col in ['vs_v2_ic','vs_lowvol_liq_ic','vs_zero_mae','vs_v2_ridge_mae','accuracy_vs_not_up']:
                        if col in aligned:
                            tests[col]=[interval(aligned[col],b,.05/16)[0] for b in (5,10)]
                    summary.update(candidate=name,partition=part,dates=len(stats),stock_dates=int(stats.n.sum()),
                                   baseline_train_prevalence=prevalence,baseline_brier=prevalence**2+summary['observed_up']*(1-2*prevalence),
                                   **{f'{k}_lower_{b}':v[i] for k,v in tests.items() for i,b in enumerate((5,10))})
                    records.append(summary)
        pd.DataFrame(records).to_csv(HERE/'V3_MODEL_COMPARISON.csv',index=False)
        result=dict(approval_sha256=pin,completed=len(artifacts),failed=errors,attempted=len(artifacts)+len(errors),
                    elapsed=round(time.monotonic()-started,2),root=str(target),hashes=artifacts,job=job.status(),
                    production_promoted=False,additional_retries=0,comparison=records)
        write_json(HERE/'V3_FITTING_RECEIPT.json',result)
        return result
    finally:
        watchdog.cancel()
