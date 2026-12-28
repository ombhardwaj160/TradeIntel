"""Bounded chronological research; previous final periods cannot tune a trial."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,gc
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score,precision_score,recall_score,roc_auc_score
from src.intelligence.alpha_models import AlphaForecaster,KINDS
from src.intelligence.alpha_features import FEATURES
from src.intelligence.engine import write_json,bounded_fit
from src.intelligence.validation import chronological_folds,binary_metrics
from src.intelligence.statistics import block_bootstrap_ci,block_sign_pvalue,holm_adjust


def read_panel(path,cutoff=None):
    import duckdb
    from src.quant.control import runtime
    tmp_dir=runtime()/'tmp';tmp_dir.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect(':memory:');con.execute('SET threads=2');con.execute("SET memory_limit='2GB'");con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
    try:
        where='input_available AND cross_section_size>=50 AND label_return_1 IS NOT NULL AND label_market_1 IS NOT NULL'
        params=[str(path)]
        if cutoff is not None:where+=' AND origin_time<? AND label_end_1<?';params.extend([pd.Timestamp(cutoff).to_pydatetime()]*2)
        result=con.execute('SELECT * FROM read_parquet(?) WHERE '+where,params).fetchdf()
    finally:con.close()
    for name in ('origin_time','event_end','label_end_1','label_end_5','label_end_20'):
        result[name]=pd.to_datetime(result[name],utc=True)
    result['label_end']=pd.concat([result.event_end,result.label_end_1],axis=1).max(axis=1)
    return result.sort_values(['origin_time','instrument']).reset_index(drop=True)


def rank_correlations(frame,estimate,target):
    d=pd.DataFrame(dict(time=frame.origin_time.to_numpy(),estimate=np.asarray(estimate),target=np.asarray(target))).dropna();by=d.groupby('time')
    a=by.estimate.rank();b=by.target.rank();a-=a.groupby(d.time).transform('mean');b-=b.groupby(d.time).transform('mean');den=np.sqrt((a*a).groupby(d.time).sum()*(b*b).groupby(d.time).sum())
    return ((a*b).groupby(d.time).sum()/den.replace(0,np.nan)).dropna()


def metrics(frame,prediction,frequency):
    y=frame.label_return_1.to_numpy(float);mu=prediction.return_estimate.to_numpy(float);classes=y>0;p=prediction.p_up.to_numpy(float);predicted=p>=.5
    result=dict(events=len(frame),dates=int(frame.origin_time.nunique()),stocks=int(frame.instrument.nunique()),point_direction_accuracy=float(np.mean((mu>0)==classes)),calibrated_direction_accuracy=float(np.mean(predicted==classes)),balanced_accuracy=float(balanced_accuracy_score(classes,predicted)),precision=float(precision_score(classes,predicted,zero_division=0)),recall=float(recall_score(classes,predicted,zero_division=0)),mae_pct=float(np.mean(abs(mu-y))),zero_mae_pct=float(np.mean(abs(y))),class_frequency_accuracy=float(np.mean((frequency>=.5)==classes)),always_up_accuracy=float(classes.mean()),up_probability=binary_metrics(p,classes,frequency),
                return_interval_coverage=float(((y>=prediction.return_low)&(y<=prediction.return_high)).mean()),ood_rate=float(prediction.ood.mean()))
    result['up_auc']=float(roc_auc_score(classes,p)) if len(np.unique(classes))==2 else None
    ic=rank_correlations(frame,mu,frame.label_market_residual_1);result['rank_ic']=block_bootstrap_ci(ic);result['rank_ic_pvalue']=block_sign_pvalue(ic)
    daily=pd.DataFrame(dict(date=frame.origin_time.to_numpy(),mae_gain=abs(y)-abs(mu-y))).groupby('date').mae_gain.mean();result['zero_mae_improvement']=block_bootstrap_ci(daily)
    if 'p_target' in prediction:
        mask=frame.target_before_stop.notna()&frame.net_return_pct.notna()
        if mask.any() and 'baseline_target_frequency' not in frame:raise ValueError('Target baseline must come from training, never held-out prevalence')
        result['target_before_stop']=binary_metrics(prediction.loc[mask,'p_target'],frame.loc[mask,'target_before_stop'],frame.loc[mask,'baseline_target_frequency']) if mask.any() else None
        result['selective_coverage']=[]
        for threshold in (.5,.55,.6,.65,.7):
            select=(prediction.p_profit>=threshold)&(prediction.net_estimate>0)&~prediction.ood&mask
            result['selective_coverage'].append(dict(profit_probability=threshold,coverage=float(select.mean()),events=int(select.sum()),mean_event_net_pct=float(frame.loc[select,'net_return_pct'].mean()) if select.any() else None,target_rate=float(frame.loc[select,'target_before_stop'].mean()) if select.any() else None))
    return result


def select_development_parameters(development,folder,policy,trials=6):
    import optuna
    first=next(chronological_folds(development,folds=3,test_dates=60,window_dates=45));prior=development.iloc[first.fit].copy();dates=sorted(prior.origin_time.unique());validation_start=dates[-80];fit_end=dates[-105]
    fit=bounded_fit(prior[(prior.origin_time<fit_end)&(prior.label_end<fit_end)],80000);validation=prior[prior.origin_time>=validation_start]
    names=[f for f in FEATURES if f in fit and fit[f].notna().mean()>.5 and fit[f].nunique()>2]
    # Optuna's append-only journal avoids SQLAlchemy's optional native DLL,
    # which Windows Application Control blocks on this machine.
    journal=str(Path(folder)/'optuna.journal')
    storage=optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(journal,lock_obj=optuna.storages.journal.JournalFileOpenLock(journal)))
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=37),study_name='phase3_pre_final_residual_alpha',storage=storage,load_if_exists=True)
    def objective(trial):
        parameters=dict(n_estimators=trial.suggest_categorical('n_estimators',[120,200]),max_depth=trial.suggest_categorical('max_depth',[3,5]),min_child_samples=trial.suggest_categorical('min_child_samples',[60,120]),reg_lambda=trial.suggest_categorical('reg_lambda',[1.,4.]))
        parameters['num_leaves']=min(31,2**parameters['max_depth']-1)
        model=AlphaForecaster('market_residual',parameters,names).fit(fit,fit_secondary=False);raw=model.raw(validation);ic=rank_correlations(validation,raw.return_estimate,validation.label_market_residual_1)
        score=float(ic.mean()) if len(ic) else -1.;trial.set_user_attr('validation_dates',len(ic));trial.set_user_attr('mae_pct',float(np.mean(abs(raw.return_estimate-validation.label_return_1))));return score
    study.optimize(objective,n_trials=min(8,max(1,int(trials))),timeout=240,n_jobs=1)
    params=study.best_params;params['num_leaves']=min(31,2**params['max_depth']-1)
    record=dict(parameters=params,features=names,fit_end=str(fit_end),validation_start=str(validation_start),validation_end=str(validation.origin_time.max()),trials=[dict(number=t.number,value=t.value,state=str(t.state),parameters=t.params,details=t.user_attrs) for t in study.trials],policy_hash=policy['sha256'],old_test_used=False)
    write_json(Path(folder)/'parameter_selection.json',record);return params,names


def run_development(panel_path,policy,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);cutoff=pd.Timestamp(policy['phase3_development_end'],tz='Asia/Kolkata')+pd.Timedelta(days=1);p=read_panel(panel_path,cutoff)
    params,names=select_development_parameters(p,folder,policy);folds=list(chronological_folds(p,folds=3,test_dates=60,window_dates=45));records=[]
    write_json(folder/'predeclared_candidates.json',dict(kinds=list(KINDS),policy=policy,parameters=params,features=names,selection='Date-block rank IC on development folds; no final-period threshold selection',strict_execution_gate='Original p_target>=.55, p_profit>=.55, net lower>0, positive net, primary signal, no OOD; never relaxed'))
    for kind in KINDS:
        predictions=[];reports=[]
        for number,fold in enumerate(folds):
            train=bounded_fit(p.iloc[fold.fit],140000);print('Development',kind,'fold',number+1,'stocks',train.instrument.nunique(),flush=True)
            # Secondary executable heads are fitted once on the winning version;
            # model comparison itself cannot use future trade-outcome columns.
            model=AlphaForecaster(kind,params,names).fit(train,fit_secondary=False);model.calibrate(p.iloc[fold.calibration],p.iloc[fold.conformal]);test=p.iloc[fold.test].copy();pred=model.predict(test)
            report=metrics(test,pred,model.training_frequency);reports.append(report)
            for key in pred:test[key]=pred[key]
            test['baseline_frequency']=model.training_frequency;test['fold']=number;predictions.append(test)
            del model;gc.collect()
        combined=pd.concat(predictions).sort_values(['origin_time','instrument']).reset_index(drop=True);combined.to_parquet(folder/(kind+'_development.parquet'),index=False)
        raw=combined[[c for c in ('return_estimate','p_up','return_low','return_high','ood') if c in combined]];m=metrics(combined,raw,combined.baseline_frequency.to_numpy())
        score=m['rank_ic'].get('mean',-1.);record=dict(kind=kind,metrics=m,folds=reports,selection_score=score,qualified=False);records.append(record)
        write_json(folder/'development_results.json',dict(records=records,policy_hash=policy['sha256'],all_failures_retained=True))
        print('Completed',kind,'rankIC',score,'MAE',m['mae_pct'],'direction',m['point_direction_accuracy'],flush=True)
        del combined,predictions,raw,test,pred;gc.collect()
    meaningful=[r for r in records if r['kind']!='mean'];adjusted=holm_adjust([r['metrics']['rank_ic_pvalue'] or 1. for r in meaningful])
    for r,pvalue in zip(meaningful,adjusted):r['rank_ic_holm_pvalue']=float(pvalue)
    winner=max(meaningful,key=lambda r:r['selection_score']);selection=dict(kind=winner['kind'],parameters=params,features=names,policy=policy,selected_at=datetime.now(timezone.utc).isoformat(),development_only=True,qualified=False,reason='Best pre-final rank IC; not a live trading qualification',records=records)
    selection['sha256']=hashlib.sha256(json.dumps(selection,sort_keys=True).encode()).hexdigest();write_json(folder/'frozen_selection.json',selection)
    return selection
