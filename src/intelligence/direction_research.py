"""Pre-registered, bounded development experiments. Observed final dates excluded."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,balanced_accuracy_score
from src.intelligence.direction_models import ALL,BASE,FAMILIES,FitBudget,DirectionModel,HierarchicalDirection,EqualEnsemble,balanced_sample,Processor,date_weights
from src.intelligence.direction_metrics import probability_report,selective_thresholds,evaluate_selective,paired_date_test,holm_flags
from src.intelligence.reliability import require_market_context
from src.intelligence.labels import close_times

TARGETS=['close_1','open_1','close_3','close_5','close_10','close_20','market_relative_1','sector_relative_1','friction_1']


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=str),encoding='utf-8')


def development_panel(runtime):
    import duckdb
    root=Path(runtime);folder=root/'phase6';folder.mkdir(exist_ok=True);cache=folder/'development_panel.parquet'
    if cache.exists():return pd.read_parquet(cache)
    con=duckdb.connect(':memory:');con.execute('SET threads=2');con.execute("SET memory_limit='1GB'");(folder/'tmp').mkdir(exist_ok=True);con.execute('SET temp_directory=?',[str(folder/'tmp')]);con.execute('SET enable_progress_bar=false')
    base=root/'phase3/research_data/alpha_panel.parquet'
    try:
        symbols=[r[0] for r in con.execute("SELECT DISTINCT instrument FROM read_parquet(?) WHERE origin_time<TIMESTAMPTZ '2023-01-01' AND input_available",[str(base)]).fetchall()]
        symbols=sorted(symbols,key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:120]
        columns={r[0] for r in con.execute('DESCRIBE SELECT * FROM read_parquet(?)',[str(base)]).fetchall()}
        overridden={'market_ret1','market_ret5','market_ret20','market_vol20','market_relative5','market_relative20'}
        fields=['b.instrument','b.origin_time','b.sector','b.source_version','b.close','b.label_sector_1 AS sector_actual']+[f'b."{n}"' for n in ALL if n in columns and n not in overridden]
        fields += ['m.market_ret1','m.market_ret5','m.market_ret20','m.market_vol20','b.ret5-m.market_ret5 AS market_relative5','b.ret20-m.market_ret20 AS market_relative20']
        fields += ['l1.known_cost_floor','l1.label_open_return AS open_1']
        joins=[];params=[str(base),str(root/'phase4/research_data/market_context.parquet')]
        for h in [1,3,5,10,20]:
            fields += [f'l{h}.label_close_return AS close_{h}',f'l{h}.label_end AS end_{h}',f'l{h}.net_return_pct AS net_{h}',f'l{h}.estimated_charges AS charges_{h}',f'l{h}.quantity AS quantity_{h}',f'l{h}.entry_price AS entry_{h}']
            joins.append(f'JOIN read_parquet(?) l{h} ON b.instrument=l{h}.instrument AND b.origin_time=l{h}.origin_time AND b.source_version=l{h}.source_version');params.append(str(root/f'phase4/research_data/labels_{h}d.parquet'))
        query='SELECT '+','.join(fields)+' FROM read_parquet(?) b JOIN read_parquet(?) m ON b.origin_time=m.origin_time '+' '.join(joins)+" WHERE b.instrument IN (SELECT unnest(?)) AND b.origin_time<TIMESTAMPTZ '2023-01-01' AND b.input_available AND b.cross_section_size>=50 AND l1.label_available AND l1.past_sessions_complete"
        params.append(symbols);p=con.execute(query,params).fetchdf()
    finally:con.close()
    p['origin_time']=pd.to_datetime(p.origin_time,utc=True)
    for h in [1,3,5,10,20]:p[f'end_{h}']=pd.to_datetime(p[f'end_{h}'],utc=True)
    reference=pd.read_parquet(root/'phase4/research_data/reference_nifty50.parquet');times=pd.DatetimeIndex(close_times(reference,'1d')).tz_convert('UTC')
    market=dict(zip(times,(reference.close.shift(-1)/reference.close-1)*100));p['market_actual']=p.origin_time.map(market)
    p['market_relative_1']=p.close_1-p.market_actual;p['sector_relative_1']=p.close_1-p.sector_actual
    p=p.replace([np.inf,-np.inf],np.nan).sort_values(['origin_time','instrument']).reset_index(drop=True)
    # Critical market inputs fail closed; they are never inference-time median fills.
    good=np.isfinite(p[['market_ret1','market_ret5','market_ret20','market_vol20']]).all(axis=1)
    p=p[good].copy();require_market_context(p)
    for n in p.select_dtypes(include='float64'):p[n]=p[n].astype('float32')
    for n in ['instrument','sector','source_version']:p[n]=p[n].astype('category')
    p.to_parquet(cache,index=False)
    write(folder/'development_sources.json',dict(symbols=symbols,sampling='First120 SHA256 instrument identifiers, fixed before model results',rows=len(p),first=str(p.origin_time.min()),last=str(p.origin_time.max()),cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),old_final_excluded=True,membership_point_in_time_verified=False))
    return p


def target_frame(panel,target):
    h=int(target.split('_')[-1]);h=1 if target in ['market_relative_1','sector_relative_1','friction_1'] else h
    p=panel.copy();p['actual']=p.close_1 if target=='friction_1' else p[target];p['label_end']=p[f'end_{h}'];p['event_net_pct']=p[f'net_{h}'];p['event_charges']=p[f'charges_{h}'];p['event_quantity']=p[f'quantity_{h}'];p['event_entry']=p[f'entry_{h}']
    p=p[p.actual.notna() & p.label_end.notna() & (p.label_end<pd.Timestamp('2023-01-01',tz='UTC'))].copy()
    p['y']=np.where(p.actual>p.known_cost_floor,1,np.where(p.actual < -p.known_cost_floor,-1,0)) if target=='friction_1' else (p.actual>0).astype(int)
    assert p.origin_time.max()<pd.Timestamp('2023-01-01',tz='UTC') and p.label_end.max()<pd.Timestamp('2023-01-01',tz='UTC')
    return p


def partitions(p,fit_end,calibration_year,validation_year):
    times=pd.DatetimeIndex(sorted(p.origin_time.unique()))
    def cutoff(value):
        index=times.searchsorted(pd.Timestamp(value,tz='UTC'))
        return times[max(0,index-21)]
    start=f'{calibration_year}-01-01';mid=f'{calibration_year}-07-01';validation=f'{validation_year}-01-01'
    train=p[(p.origin_time<=pd.Timestamp(fit_end,tz='UTC')) & (p.label_end<cutoff(start))]
    calibration=p[(p.origin_time>=pd.Timestamp(start,tz='UTC')) & (p.origin_time<pd.Timestamp(mid,tz='UTC')) & (p.label_end<cutoff(mid))]
    conformal=p[(p.origin_time>=pd.Timestamp(mid,tz='UTC')) & (p.origin_time<pd.Timestamp(validation,tz='UTC')) & (p.label_end<cutoff(validation))]
    test=p[(p.origin_time>=pd.Timestamp(validation,tz='UTC')) & (p.origin_time<pd.Timestamp(f'{validation_year+1}-01-01',tz='UTC'))]
    if min(len(x) for x in [train,calibration,conformal,test])<100:raise ValueError('Insufficient chronological development partition')
    assert train.label_end.max()<calibration.origin_time.min() and calibration.label_end.max()<conformal.origin_time.min() and conformal.label_end.max()<test.origin_time.min()
    return tuple(x.reset_index(drop=True) for x in [train,calibration,conformal,test])


def pnl_report(frame,p,selected=None):
    selected=np.ones(len(p),bool) if selected is None else selected
    trade=(np.asarray(p)>=.5)&selected;returns=np.where(trade,frame.event_net_pct,0.);fees=np.where(trade,frame.event_charges,0.);notional=np.where(trade,frame.event_entry*frame.event_quantity,0.);pnl=notional*returns/100
    return dict(long_attempts=int(trade.sum()),mean_policy_net_return_per_opportunity_pct=float(np.nanmean(returns)),sum_independent_event_net_pnl_inr=float(np.nansum(pnl)),sum_event_charges_inr=float(np.nansum(fees)),aggregate_event_entry_notional_inr=float(np.nansum(notional)),note='Existing next-open stop-or-time cash execution scenario; NOT-UP/abstentions remain cash. Event sums are not a capital-managed portfolio. Price-direction labels and execution-profit labels are different targets.')


def fit_binary(kind,train,calibration,budget,features=None):
    model=HierarchicalDirection() if kind=='hierarchical_market_sector_residual' else DirectionModel(kind,features)
    train=balanced_sample(train,80000);calibration=balanced_sample(calibration,60000)
    model.fit(train,train.y.to_numpy(),budget);model.calibrate(calibration,calibration.y.to_numpy(),budget)
    return model


def baselines(train,test):
    prior=float(train.y.mean());sector=np.where(test.sector_ret5.notna(),(test.sector_ret5>0).astype(float),prior)
    values={'always_up':np.ones(len(test)),'always_down':np.zeros(len(test)),'historical_frequency':np.full(len(test),prior),'momentum5':(test.ret5>0).to_numpy(float),'market5':(test.market_ret5>0).to_numpy(float),'sector5':sector}
    return {name:probability_report(test,test.y,p) for name,p in values.items()}


def multiclass_friction(train,calibration,test,budget):
    train=balanced_sample(train,80000);processor=Processor().fit(train,ALL)
    model=budget.fit(LogisticRegression(C=.1,max_iter=250),processor.transform(train),train.y,sample_weight=date_weights(train))
    raw=model.predict_proba(processor.transform(calibration));cal=budget.fit(LogisticRegression(C=.1,max_iter=200),np.log(np.clip(raw,1e-6,1)),calibration.y)
    p=cal.predict_proba(np.log(np.clip(model.predict_proba(processor.transform(test)),1e-6,1)));pred=cal.classes_[np.argmax(p,axis=1)]
    return dict(target='friction_1',rows=len(test),independent_dates=int(test.origin_time.nunique()),ordinary_three_state_accuracy=float(accuracy_score(test.y,pred)),balanced_accuracy=float(balanced_accuracy_score(test.y,pred)),directional_coverage=float(np.mean(pred!=0)),confusion_down_flat_up=confusion_matrix(test.y,pred,labels=[-1,0,1]).tolist(),up_one_vs_rest=probability_report(test,test.y.eq(1),p[:,list(cal.classes_).index(1)]),down_one_vs_rest=probability_report(test,test.y.eq(-1),p[:,list(cal.classes_).index(-1)]),label_note='All UP, DOWN and within-friction observations retained. This target accuracy is not binary direction accuracy.'),dict(processor=processor,model=model,calibrator=cal)


def run(runtime):
    import joblib
    from src.intelligence.direction_models import require_available_budget
    require_available_budget(runtime,140)
    root=Path(runtime);folder=root/'phase6';plan=json.loads((folder/'PRE_REGISTRATION.json').read_text());assert plan['maximum_total_fits']==140
    run_id='direction_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S');output=folder/'experiments'/run_id;output.mkdir(parents=True,exist_ok=False)
    write(output/'PLAN.json',plan);budget=FitBudget(140,plan['maximum_training_seconds']);panel=development_panel(root)
    core=['logistic','balanced_logistic','lightgbm','xgboost','catboost','hierarchical_market_sector_residual','regime_logistic'];records={k:[] for k in core+['equal_weight_calibrated_ensemble']};errors=[];feature_tests={};target_reports={};models_2021={}
    p=target_frame(panel,'close_1')
    for validation,fit_end,calyear in [(2019,'2017-12-31',2018),(2021,'2019-12-31',2020)]:
        train,cal,conf,test=partitions(p,fit_end,calyear,validation);fold_models={}
        for kind in core:
            try:
                model=fit_binary(kind,train,cal,budget);fold_models[kind]=model;prob=model.predict(test);cp=model.predict(conf);thresholds=selective_thresholds(conf,conf.y,cp)
                result=dict(validation_year=validation,metrics=probability_report(test,test.y,prob),baselines=baselines(train,test),selective=evaluate_selective(test,test.y,prob,thresholds),pnl=pnl_report(test,prob),qualified=False)
                records[kind].append(result)
                print('Direction development',validation,kind,'brier',result['metrics']['brier'],flush=True)
            except Exception as exc:errors.append(dict(stage='core',validation_year=validation,kind=kind,error=str(exc)))
        ensemble_parts=[fold_models[k] for k in ['logistic','lightgbm','xgboost','catboost'] if k in fold_models]
        if len(ensemble_parts)==4:
            model=EqualEnsemble(ensemble_parts);prob=model.predict(test);thresholds=selective_thresholds(conf,conf.y,model.predict(conf));records[model.kind].append(dict(validation_year=validation,metrics=probability_report(test,test.y,prob),baselines=baselines(train,test),selective=evaluate_selective(test,test.y,prob,thresholds),pnl=pnl_report(test,prob),qualified=False));fold_models[model.kind]=model
        if validation==2021:
            models_2021=fold_models
            baseline=fit_binary('logistic',train,cal,budget,BASE);bp=baseline.predict(test)
            for family,names in FAMILIES.items():
                try:
                    challenger=fit_binary('logistic',train,cal,budget,BASE+names);cp=challenger.predict(test);r=paired_date_test(test,test.y,bp,cp);r['metrics']=probability_report(test,test.y,cp);feature_tests[family]=r
                except Exception as exc:errors.append(dict(stage='feature_family',family=family,error=str(exc)))
            feature_tests=holm_flags(feature_tests)
    eligible={k:v for k,v in records.items() if len(v)==2}
    if not eligible:raise ValueError('No challenger completed both pre-registered development folds')
    scores={k:float(np.mean([r['metrics']['decision_date_brier'] for r in v])) for k,v in eligible.items()};winner=min(scores,key=scores.get)
    # Distinct targets are benchmarked separately; no cross-target model selection.
    for target in TARGETS[1:]:
        try:
            p=target_frame(panel,target);train,cal,conf,test=partitions(p,'2019-12-31',2020,2021)
            if target=='friction_1':r,_=multiclass_friction(train,cal,test,budget);target_reports[target]=r
            else:
                model=fit_binary('logistic',train,cal,budget);prob=model.predict(test);target_reports[target]=dict(target=target,metrics=probability_report(test,test.y,prob),baselines=baselines(train,test),pnl=pnl_report(test,prob),selective=evaluate_selective(test,test.y,prob,selective_thresholds(conf,conf.y,model.predict(conf))))
        except Exception as exc:errors.append(dict(stage='target',target=target,error=str(exc)))
    # New artifacts only. Final fit/calibration/threshold periods all precede2023.
    published={};model_dir=folder/'models'/run_id;model_dir.mkdir(parents=True,exist_ok=False)
    for target in TARGETS:
        try:
            p=target_frame(panel,target);train,cal,conf,threshold_data=partitions(p,'2020-12-31',2021,2022)
            if target=='friction_1':
                metrics,model=multiclass_friction(train,cal,threshold_data,budget);artifact=dict(target=target,kind='three_state_logistic',model=model,thresholds={},qualified=False)
            else:
                kind=winner if target=='close_1' else 'logistic'
                if kind=='equal_weight_calibrated_ensemble':model=EqualEnsemble([fit_binary(k,train,cal,budget) for k in ['logistic','lightgbm','xgboost','catboost']])
                else:model=fit_binary(kind,train,cal,budget)
                probabilities=model.predict(threshold_data);thresholds=selective_thresholds(threshold_data,threshold_data.y,probabilities)
                positive=float(train.loc[train.y.eq(1),'actual'].mean());negative=float(train.loc[train.y.eq(0),'actual'].mean())
                cp=model.predict(conf);mu=model.mean(conf) if isinstance(model,HierarchicalDirection) else cp*positive+(1-cp)*negative
                errors_absolute=np.abs(conf.actual.to_numpy()-mu);quantile=min(1.,np.ceil((len(conf)+1)*.8)/len(conf));radius=float(np.quantile(errors_absolute,quantile,method='higher'))
                artifact=dict(target=target,kind=kind,model=model,thresholds=thresholds,qualified=False,return_interval_radius=radius,training_class_frequency=float(train.y.mean()),mean_return_if_up=positive,mean_return_if_notup=negative,interval_note='80% split-conformal development interval; future coverage is unqualified.')
            path=model_dir/(target+'.joblib');joblib.dump(artifact,path,compress=3);published[target]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),kind=artifact['kind'],qualified=False,fit_end='2020-12-31',calibration_year=2021,threshold_year=2022)
        except Exception as exc:errors.append(dict(stage='final_artifact',target=target,error=str(exc)))
    report=dict(id=run_id,created_at=datetime.now(timezone.utc).isoformat(),plan_sha256=hashlib.sha256((folder/'PRE_REGISTRATION.json').read_bytes()).hexdigest(),development_only=True,old_final_or_forward_used_for_selection=False,incumbent_models_retrained=0,core_results=records,development_brier_scores=scores,selected_development_recipe=winner,feature_family_tests=feature_tests,target_reports=target_reports,model_artifacts=published,failures=errors,fit_count=budget.fits,elapsed_training_seconds=time.monotonic()-budget.started,qualified=False,automatic_promotion=False,live_orders=False,budget_inr=0,unavailable_features=plan['unavailable_pit_features'],limitations=['Historical membership, sectors and original global dissemination vintages are unverified.','These are reused chronological development periods, not a new untouched final test.','Future incumbent/challenger paired decision dates are required for qualification.','Abstention does not remove errors from full-population raw accuracy.'])
    write(output/'RESULTS.json',report);write(folder/'LATEST_RESEARCH.json',dict(report=str(output/'RESULTS.json'),id=run_id,models=published,qualified=False))
    lines=['# Phase6 direction development report','',f'Run: {run_id}. Development only; no observed2023+ final/forward data used for model selection.','', '| Recipe | Mean development Brier |2019 accuracy|2021 accuracy|','|---|---:|---:|---:|']
    for k,v in eligible.items():lines.append(f"|{k}|{scores[k]:.6f}|{v[0]['metrics']['accuracy']:.4f}|{v[1]['metrics']['accuracy']:.4f}|")
    lines+=['',f'Selected development recipe: {winner}. This is not forward qualification or automatic promotion.',f'Fits: {budget.fits}/140. Budget INR0. All incumbent frozen models preserved.','', 'See RESULTS.json for natural-frequency baselines, all metrics, date-block intervals, target separation, feature-family Holm tests, calibration and accuracy-versus-coverage.','', 'Unavailable original-vintage delivery, announcements and earnings histories were not fabricated.']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return report
