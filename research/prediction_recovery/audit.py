"""Read-only replay of saved forecasts and development artifacts."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from datetime import datetime

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[key]='2'
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
APP=HERE.parents[1]
R=Path(os.environ.get('TRADEINTEL_RUNTIME',str(APP/'runtime')))
DEADLINE=datetime.fromisoformat('2026-12-08T20:22:48+05:30')
DATES=['2026-12-02','2026-12-03','2026-12-04','2026-12-07','2026-12-08']
NAMES={'direction_20261201T153232_close_1':'xgb','frozen_alpha_1d_20261129T040637_29332d':'incumbent',
       'baseline_control_20261201T164634':'control'}
sys.path.insert(0,str(APP))


def check():
    if datetime.now(DEADLINE.tzinfo)>=DEADLINE:
        raise TimeoutError('Initial 20-minute audit budget reached')


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path,digest):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,str(path)
    return Path(path)


def write(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def rows():
    db=R/'phase6'/'shadow.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
        picks=','.join('?' for _ in DATES)
        raw=c.execute(f"""SELECT p.id,p.model_id,p.instrument,p.source_version,p.created_at,p.data_asof,
            p.entry_due,p.input_sha256,p.body,p.sha256,o.body,o.sha256,o.observed_at
            FROM predictions p LEFT JOIN outcomes o ON p.id=o.prediction_id
            WHERE p.target='close_1' AND substr(p.entry_due,1,10) IN ({picks}) ORDER BY p.entry_due,p.instrument""",DATES).fetchall()
    data=[]
    for ident,model,inst,version,created,asof,entry,input_sha,body,body_sha,raw_out,out_sha,observed in raw:
        if model not in NAMES:
            continue
        p=json.loads(body)
        assert hashlib.sha256(body.encode()).hexdigest()==body_sha
        local=datetime.fromisoformat(entry); cutoff=local.replace(hour=9,minute=0)
        assert datetime.fromisoformat(asof)<=datetime.fromisoformat(created)<cutoff
        assert input_sha==p['input_snapshot_sha256']
        outcome=json.loads(raw_out) if raw_out else {}
        if raw_out:
            assert hashlib.sha256(raw_out.encode()).hexdigest()==out_sha
            assert datetime.fromisoformat(observed)>=datetime.fromisoformat(p['label_end'])
        data.append(dict(id=ident,model=NAMES[model],instrument=inst,session=entry[:10],source_version=version,
            input_sha=input_sha,path=p['input_snapshot_path'],p=p['p_up'],mu=p['expected_target_return_pct'],
            origin=asof,created=created,
            pred=p['raw_class'],drift=p.get('drift_fraction'),sector=p['sector'],qualified=p['qualified'],
            boundary=p.get('feature_provenance'),actual=outcome.get('label'),ret=outcome.get('actual_target_return_pct'),
            artifact=p.get('artifact_sha256')))
    return data


def previews(pd):
    paths=['eval_20261203/PREDICTED_VS_ACTUAL.csv','eval_20261204/DEC4_PREDICTED_VS_ACTUAL.csv',
           'eval_20261207/late_check/DEC7_PREDICTED_VS_ACTUAL.csv','eval_20261208/DEC8_PREDICTED_VS_ACTUAL.csv']
    frames=[]
    for path in paths:
        f=pd.read_csv(WORK/path,usecols=['prediction_id','target','actual_class','target_return_pct','reconciliation_status'])
        condition=f.target.eq('close_1') & f.actual_class.notna() & f.reconciliation_status.str.startswith(
            ('Official NSE and frozen prefix verified','Provisional official NSE; maturity gate pending',
             'Provisional NSE · 4 Dec 08:00 IST gate'))
        frames.append(f.loc[condition,['prediction_id','actual_class','target_return_pct']])
    p=pd.concat(frames,ignore_index=True)
    assert p.prediction_id.is_unique
    return p.rename(columns={'prediction_id':'id','actual_class':'preview_label','target_return_pct':'preview_return'})


def describe(frame,kind):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    result=[]
    for (session,model),g in frame.groupby(['session','model'],sort=True):
        obs=g.actual.astype(int)
        result.append(dict(kind=kind,session=session,model=model,n=len(g),correct=int(g.pred.eq(obs).sum()),
            accuracy=g.pred.eq(obs).mean(),actual_up=obs.mean(),predicted_up=g.pred.mean(),
            brier=((g.p-obs)**2).mean(),auc=roc_auc_score(obs,g.p) if obs.nunique()>1 else None,
            mean_p=g.p.mean(),std_p=g.p.std(),mean_prediction=g.mu.mean(),std_prediction=g.mu.std(),
            actual_mean=g.ret.mean(),actual_std=g.ret.std(),mae=(g.mu-g.ret).abs().mean(),
            point_up=g.mu.gt(0).mean(),return_ic=g.mu.corr(g.ret,method='spearman'),
            signed_accuracy=g.mu.gt(0).eq(obs).mean(),wrong_point_or_prob=int(g.mu.gt(0).ne(g.pred).sum())))
    return result


def matched(p):
    import pandas as pd
    common=(p.groupby(['session','instrument','input_sha']).filter(lambda g:len(g)==3 and g.model.nunique()==3
                                                                  and g.actual.nunique()==1 and g.ret.max()-g.ret.min()<1e-9))
    assert not common.duplicated(['session','model','instrument']).any()
    return common


def inference(frame,artifact,pd,np):
    model=artifact['model']
    plus,minus=[artifact[key] for key in ('mean_return_if_up','mean_return_if_notup')]
    p=model.predict(frame)
    raw=model.raw(frame)
    z=model.processor.transform(frame)
    mu=p*plus+(1-p)*minus
    np.testing.assert_allclose(p,frame.p,rtol=0,atol=1e-12)
    np.testing.assert_allclose(mu,frame.mu,rtol=0,atol=1e-12)
    np.testing.assert_allclose(model.processor.drift(frame),frame.drift,rtol=0,atol=1e-12)
    assert np.array_equal(p>=.5,frame.pred.to_numpy())
    engine_p=model.model.predict_proba(z)[:,model.classes.index(1)]
    np.testing.assert_allclose(raw,engine_p,rtol=0,atol=1e-12)
    info=dict(positive_class_mean=plus,nonpositive_class_mean=minus,return_break_even_probability=-minus/(plus-minus),
        training_up=artifact['training_class_frequency'],sigma_conformal=artifact['return_interval_radius'],
        threshold_rules=artifact['thresholds'],raw_cutoff_at_calibrated_half=None,
        slope=float(model.calibrator.model.coef_[0,0]),intercept=float(model.calibrator.model.intercept_[0]),
        calibration_prior=model.calibrator.prior,monotone=model.calibrator.monotone,classes=model.classes,
        replayed=len(frame),n_features=len(model.processor.names),xgb_threads=model.model.get_params().get('n_jobs'),
        sign_split=int(((p<.5)&(mu>0)).sum()),feature_names=model.processor.names)
    from scipy.special import expit
    if info['monotone'] and info['slope']>0:
        info['raw_cutoff_at_calibrated_half']=float(expit(-info['intercept']/info['slope']))
    slices=[]
    for session,g in frame.assign(raw=raw).groupby('session'):
        feat=g[model.processor.names].to_numpy(float)
        exists=np.isfinite(feat)
        out=exists&((feat<model.processor.low)|(feat>model.processor.high))
        for i,name in enumerate(model.processor.names):
            values=feat[exists[:,i],i]
            slices.append(dict(session=session,feature=name,n=len(g),missing=float((~exists[:,i]).mean()),
                out=float(out[:,i].mean()),train_median=float(model.processor.median[i]),
                forward_median=float(np.median(values)) if len(values) else None))
    daily=(frame.assign(raw=raw,raw_up=raw>=.5,split=(p<.5)&(mu>0),point_positive=mu>0)
           .groupby('session').agg(n=('p','size'),raw_up=('raw_up','mean'),raw_mean=('raw','mean'),raw_std=('raw','std'),
            p_mean=('p','mean'),p_std=('p','std'),p_max=('p','max'),split=('split','mean'),point_up=('point_positive','mean'),
            mean_mu=('mu','mean'),std_mu=('mu','std'),mean_drift=('drift','mean')).reset_index())
    return info,daily.to_dict('records'),slices


def main():
    from src.intelligence.research_job_guard import ResearchJob
    import psutil
    process=psutil.Process(); process.cpu_affinity(process.cpu_affinity()[:2]); job=ResearchJob(4*2**30)
    import joblib
    import pandas as pd
    import numpy as np
    from matched import assess
    from src.intelligence.direction_research import target_frame,partitions
    check()
    meta=read(R/'phase6/LATEST_RESEARCH.json')['models']['close_1']
    artifact=joblib.load(pin(meta['path'],meta['sha256']))
    f=pd.DataFrame(rows())
    assert f.id.is_unique and f.pred.eq(f.p.ge(.5)).all() and not f.qualified.any()
    f=f.merge(previews(pd),on='id',how='left',validate='one_to_one')
    with_both=f.actual.notna()&f.preview_label.notna()
    exact=f.loc[with_both]
    discrepancies=dict(rows=len(exact),labels_different=int(exact.actual.ne(exact.preview_label).sum()),
                       returns_different=int(((exact.ret-exact.preview_return).abs()>1e-9).sum()))
    x=f[f.model.eq('xgb')].copy()
    assert x.artifact.eq(meta['sha256']).all()
    frames=[]
    for (path,sha),g in x.groupby(['path','input_sha']):
        names=list(dict.fromkeys(['instrument','source_version','origin_time','vol20','log_turnover','ret5','sector_ret5',
                                   'market_ret1','market_vol20','breadth_advancers',*artifact['model'].processor.names]))
        inputs=pd.read_parquet(pin(path,sha),columns=names)
        assert inputs.instrument.is_unique
        j=g.merge(inputs,on='instrument',suffixes=('','_snapshot'),validate='one_to_one')
        assert len(j)==len(g) and j.source_version.eq(j.source_version_snapshot).all()
        assert j.origin_time.dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m-%d').lt(j.session).all()
        frames.append(j)
    x=pd.concat(frames,ignore_index=True)
    source_status=[]
    for (session,sha),g in x.groupby(['session','input_sha']):
        lineage=g.boundary.dropna()
        v=lineage.iloc[0] if len(lineage) else {}
        assert all(line==v for line in lineage)
        for field,value in v.get('benchmark_feature_values',{}).items():
            if field in g:
                np.testing.assert_allclose(g[field],value,atol=1e-5,rtol=0)
        source_status.append(dict(session=session,input_sha=sha,n=len(g),predicted_up=float(g.pred.mean()),
            official_scored=int(g.actual.notna().sum()),
            official_accuracy=float(g.loc[g.actual.notna(),'pred'].eq(g.loc[g.actual.notna(),'actual']).mean()) if g.actual.notna().any() else None,
            missing_sector=int(g.sector_ret5.isna().sum()),
            missing_critical={k:int(g[k].isna().sum()) for k in ('market_ret1','market_vol20')},
            benchmark=v.get('benchmark_version'),observed=v.get('benchmark_observed_at'),
            complete=v.get('benchmark_window_calendar_complete'),independent=v.get('independent_full_window_verified'),
            missing=v.get('missing_benchmark_sessions'),market_ret1=float(g.market_ret1.iloc[0]),
            market_vol20=float(g.market_vol20.iloc[0]),breadth=float(g.breadth_advancers.iloc[0])))
    info,raw_daily,drift=inference(x,artifact,pd,np)
    # Input-only perturbations. Outcomes never enter these probes and the
    # synthetic rows never leave this diagnostic.
    from src.intelligence.direction_models import FAMILIES
    processor=artifact['model'].processor
    median=dict(zip(processor.names,processor.median))
    sensitivities=[]
    for family in ('market_breadth','global','sector_rotation','relative_strength'):
        fields=set(FAMILIES[family]).intersection(median)
        independent=x.copy()
        for field in fields:
            independent[field]=median[field]
        changed=artifact['model'].predict(independent)
        for day,g in x.assign(counterfactual=changed).groupby('session'):
            sensitivities.append(dict(family=family,session=day,n=len(g),
                original_up=float(g.p.ge(.5).mean()),counterfactual_up=float(g.counterfactual.ge(.5).mean()),
                mean_delta_p=float((g.counterfactual-g.p).mean()),
                mean_abs_delta_p=float((g.counterfactual-g.p).abs().mean())))
    check()
    dev_path=R/'phase6/development_panel.parquet'
    dev_meta=read(R/'phase6/development_sources.json')
    pin(dev_path,dev_meta['cache_sha256'])
    dev=pd.read_parquet(dev_path)
    dev_sets=partitions(target_frame(dev,'close_1'),'2020-12-31',2021,2022)
    del dev
    history=[]
    for name,g in zip(('fit','calibration','conformal','threshold'),dev_sets):
        p=artifact['model'].predict(g); mu=p*info['positive_class_mean']+(1-p)*info['nonpositive_class_mean']
        raw=artifact['model'].raw(g)
        history.append(dict(split=name,rows=len(g),dates=g.origin_time.nunique(),first=str(g.origin_time.min()),
            last=str(g.origin_time.max()),last_label=str(g.label_end.max()),up=float(g.y.mean()),
            date_equal_up=float(g.groupby('origin_time').y.mean().mean()),predicted_up=float((p>=.5).mean()),
            raw_up=float((raw>=.5).mean()),positive_mu=float((mu>0).mean()),p_std=float(np.std(p)),
            accuracy=float(((p>=.5)==g.y.to_numpy()).mean()),mu_std=float(np.std(mu)),actual_std=float(g.actual.std())))
    del dev_sets
    official=matched(f[f.actual.notna()].copy())
    # Historical same-input preview remains separate even when a subset has resolved today.
    preview=f[f.preview_label.notna()].copy()
    preview['actual']=preview.preview_label
    preview['ret']=preview.preview_return
    preview=matched(preview)
    metrics=describe(official,'matured_ledger')+describe(preview,'saved_verified_preview')
    features=x[['session','instrument','source_version','vol20','log_turnover','ret5','sector_ret5','market_ret1','market_vol20','breadth_advancers','drift']].copy()
    for field in ('vol20','log_turnover','ret5','sector_ret5'):
        features[field+'_rank']=features.groupby('session')[field].rank(pct=True)
    group_rows=[]
    selections=[]
    reliability=[]
    for pool,cohort in [('matured_ledger',official),('saved_verified_preview',preview)]:
        baseline=cohort[cohort.model.eq('control')][['session','instrument','input_sha','pred']].rename(columns={'pred':'fixed_control'})
        for name,g in cohort.groupby('model'):
            g=g.merge(features,on=['session','instrument','source_version'],suffixes=('','_xgb'),validate='one_to_one')
            g=g.merge(baseline,on=['session','instrument','input_sha'],validate='one_to_one')
            if not len(g):
                continue
            g.actual=g.actual.astype(int)
            g['confidence']=np.maximum(g.p,1-g.p);g['correct']=g.pred.eq(g.actual)
            for comparator,value in [('always_up',1),('always_not_up',0),('price_volume',g.fixed_control)]:
                g['control']=value
                for t in (.52,.55,.60,.65,.70,.80,.90):
                    result=assess(g,g.confidence.ge(t))
                    result.update(pool=pool,model=name,threshold=t,comparator=comparator)
                    selections.append(result)
            def spearman(h):
                return h.confidence.corr(h.correct.astype(int),method='spearman')
            confidence=[spearman(h) for _,h in g.groupby('session')]
            bins=pd.cut(g.p,np.linspace(0,1,11),include_lowest=True)
            ece=[]
            for _,h in g.assign(bin=bins).groupby('session'):
                cells=h.groupby('bin',observed=True).agg(n=('actual','size'),p=('p','mean'),up=('actual','mean'))
                ece.append(float((cells.n*(cells.p-cells.up).abs()).sum()/len(h)))
            reliability.append(dict(pool=pool,model=name,n=len(g),dates=len(confidence),
                 date_equal_confidence_correlation=float(np.nanmean(confidence)),
                 date_equal_ece=float(np.mean(ece)),p10=float(g.p.quantile(.1)),p90=float(g.p.quantile(.9))))
            for field in ('vol20_rank','log_turnover_rank','ret5_rank','sector_ret5_rank'):
                g[field+'_band']=np.select([g[field].le(.25),g[field].gt(.75),g[field].notna()],
                                             ['low','high','middle'],default='missing')
            g['market_state']=np.where(g.market_ret1.gt(0),'prior_nifty_up','prior_nifty_not_up')
            g['drift_group']=np.where(g.drift_xgb.gt(.2),'outside_limit','within_limit')
            g['confidence_band']=pd.cut(g.confidence,[.499,.52,.55,.60,.70,1],include_lowest=True)
            for field in ('vol20_rank_band','log_turnover_rank_band','ret5_rank_band','sector_ret5_rank_band',
                          'sector','market_state','drift_group','confidence_band'):
                for key,s in g.groupby(field,observed=True):
                    daily=s.groupby('session').agg(accuracy=('correct','mean'),up=('actual','mean'),p=('p','mean'))
                    group_rows.append(dict(pool=pool,model=name,field=field,group=str(key),dates=len(daily),n=len(s),
                      accuracy=float(daily.accuracy.mean()),actual_up=float(daily.up.mean()),mean_probability=float(daily.p.mean())))
        p=cohort.pivot(index=['session','instrument','input_sha'],columns='model',values=['pred','actual']).reset_index()
        if len(p):
            for other in ('incumbent','control'):
                p['disagrees']=p[('pred','xgb')].ne(p[('pred',other)])
                p['correct']=p[('pred','xgb')].eq(p[('actual','xgb')])
                for flag,g in p.groupby('disagrees'):
                    daily=g.groupby('session').correct.mean()
                    group_rows.append(dict(pool=pool,model='xgb',field='disagreement_with_'+other,group=str(flag),dates=len(daily),
                                           n=len(g),accuracy=float(daily.mean()),actual_up=float(g[('actual','xgb')].mean())))
    pd.DataFrame(metrics).to_csv(HERE/'DAILY_MATCHED_METRICS.csv',index=False)
    pd.DataFrame(drift).to_csv(HERE/'FEATURE_DRIFT.csv',index=False)
    pd.DataFrame(group_rows).to_csv(HERE/'MISTAKE_SLICES.csv',index=False)
    pd.DataFrame(selections).to_csv(HERE/'FIXED_CONFIDENCE_DIAGNOSTICS.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(HERE/'INPUT_SENSITIVITY.csv',index=False)
    audit=dict(artifact_sha=meta['sha256'],development_panel_sha=dev_meta['cache_sha256'],
        input_snapshots=x[['session','input_sha']].drop_duplicates().to_dict('records'),
        xgb=info,replay_daily=raw_daily,development=history,source_status=source_status,
        ledger_total=len(f),ledger_matured=int(f.actual.notna().sum()),official_rows=len(official),preview_rows=len(preview),
        official_vs_preview=discrepancies,confidence=reliability,job=job.status(),
        runtime_seconds=round(datetime.now(DEADLINE.tzinfo).timestamp()-started,2),
        fits=0,downloads=0,ledger_writes=0)
    write(HERE/'AUDIT_RECEIPT.json',audit)
    print({k:audit[k] for k in ('ledger_total','ledger_matured','official_rows','preview_rows','official_vs_preview','job','runtime_seconds')},flush=True)


if __name__=='__main__':
    started=datetime.now(DEADLINE.tzinfo).timestamp()
    main()
