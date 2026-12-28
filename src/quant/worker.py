"""Isolated, bounded model worker. Native models only; never unpickle artifacts.

Run with: python -m src.quant.worker --input request.json --output result.json
Heavy imports intentionally stay outside Streamlit's interpreter.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('DO_NOT_TRACK','1')
import numpy as np
import pandas as pd

from src.quant.core import canonical, digest
from src.quant.validation import dataset, classes, splits, temperature, fit_temperature, metrics, strategy_summary
from src.quant.market import charges

FAMILIES=('xgboost','lightgbm','catboost')


def models(family,seed=17,overrides=None):
    extra=overrides or {}
    if family=='xgboost':
        from xgboost import XGBClassifier,XGBRegressor
        args=dict(n_estimators=100,max_depth=3,learning_rate=.04,n_jobs=2,random_state=seed,subsample=.8,colsample_bytree=.8,tree_method='hist',**extra)
        return XGBClassifier(**args),XGBRegressor(**args)
    if family=='lightgbm':
        from lightgbm import LGBMClassifier,LGBMRegressor
        args=dict(n_estimators=100,max_depth=3,num_leaves=7,learning_rate=.04,n_jobs=2,random_state=seed,verbosity=-1,**extra)
        return LGBMClassifier(**args),LGBMRegressor(**args)
    if family=='catboost':
        from catboost import CatBoostClassifier,CatBoostRegressor
        args=dict(iterations=100,depth=3,learning_rate=.04,thread_count=2,random_seed=seed,verbose=False,allow_writing_files=False,**extra)
        return CatBoostClassifier(loss_function='MultiClass',**args),CatBoostRegressor(**args)
    raise ValueError('Unsupported model family')


def probs(model,x):
    raw=np.asarray(model.predict_proba(x),float)
    result=np.zeros((len(x),3))
    for k,label in enumerate(np.asarray(model.classes_,int)): result[:,label]=raw[:,k]
    return np.maximum(result,1e-8)/np.maximum(result,1e-8).sum(axis=1,keepdims=True)


def ensemble_weights(predictions,y):
    onehot=np.eye(3)[y]
    loss=np.array([np.mean(np.sum((p-onehot)**2,axis=1)) for p in predictions])
    # Weights are learned on an earlier partition, not calibration or final test.
    raw=np.exp(-4*(loss-loss.min()))
    return raw/raw.sum(),loss


def cost_pct(row,horizon_frame):
    entry=float(row.open)
    exit=float(row.close)
    # Current schedules are estimates, historical pre-2024 fees are unknown.
    date=str(row.timestamp)[:10]
    try: cost=charges(entry,exit,100,asof=date)['total']/(entry*100)*100
    except ValueError: return None
    return float(cost)


def train(request):
    started=time.monotonic()
    horizon=int(request.get('horizon',5))
    if not request.get('provenance',{}).get('verified'):
        raise ValueError('Training requires a verified non-synthetic data manifest')
    frame=pd.read_parquet(request['candles']).sort_values('timestamp').reset_index(drop=True)
    # Only completed daily bars. A midnight-stamped daily bar still closes at 15:30 IST.
    now=pd.Timestamp.now(tz='Asia/Kolkata')
    stamps=pd.to_datetime(frame.timestamp,utc=True).dt.tz_convert('Asia/Kolkata')
    close_times=stamps.dt.normalize()+pd.Timedelta(hours=15,minutes=30)
    frame=frame[close_times<=now].reset_index(drop=True).tail(3500).reset_index(drop=True)
    x,y,data,indices=dataset(frame,horizon)
    labelled=np.flatnonzero(np.isfinite(y))
    n=len(labelled)
    if not np.array_equal(labelled,np.arange(n)): raise ValueError('Internal label gaps are unsupported')
    families=request.get('families',list(FAMILIES))
    if not families or any(f not in FAMILIES for f in families): raise ValueError('Use approved tree families')
    rows=[];fold_reports=[];model_losses={f:[] for f in families};last=None
    for fold,(fit,weight,cal,test) in enumerate(splits(n,horizon)):
        if time.monotonic()-started>300: raise TimeoutError('Training exceeded five-minute CPU budget')
        train_labels=classes(y[fit])
        if len(np.unique(train_labels))<3: raise ValueError('Training data must contain all three return classes')
        trained=[];wp=[];cp=[];tp=[];cr=[];tr=[]
        for family in families:
            classifier,regressor=models(family)
            classifier.fit(x[fit],train_labels)
            regressor.fit(x[fit],y[fit])
            trained.append((classifier,regressor))
            wp.append(probs(classifier,x[weight]));cp.append(probs(classifier,x[cal]));tp.append(probs(classifier,x[test]))
            cr.append(regressor.predict(x[cal]));tr.append(regressor.predict(x[test]))
        weights,losses=ensemble_weights(wp,classes(y[weight]))
        for family,loss in zip(families,losses): model_losses[family].append(float(loss))
        calibration_probs=np.average(cp,axis=0,weights=weights)
        t=fit_temperature(calibration_probs,classes(y[cal]))
        p=temperature(np.average(tp,axis=0,weights=weights),t)
        estimate=np.average(tr,axis=0,weights=weights)
        residual=np.abs(y[cal]-np.average(cr,axis=0,weights=weights))
        # Finite-sample conservative conformal quantile. Dependent market series do
        # not guarantee IID coverage; realised OOS coverage is reported explicitly.
        quantile=min(1.,np.ceil((len(residual)+1)*.8)/len(residual))
        radius=float(np.quantile(residual,quantile,method='higher'))
        baseline=(np.bincount(train_labels,minlength=3)+.5)/(len(fit)+1.5)
        for j,index in enumerate(test):
            origin_raw=int(indices[index]);entry=frame.iloc[origin_raw+1];exit=frame.iloc[origin_raw+horizon]
            fee=cost_pct(pd.Series(dict(open=entry.open,close=exit.close,timestamp=entry.timestamp)),None)
            rows.append(dict(fold=fold,origin=str(data.iloc[index].timestamp),target=str(exit.timestamp),entry=float(entry.open),exit=float(exit.close),
                             actual_return_pct=float(100*(exit.close/entry.open-1)),close_return_pct=float(y[index]),estimate_pct=float(estimate[j]),probabilities=p[j].tolist(),baseline=baseline.tolist(),
                             low_pct=float(estimate[j]-radius),high_pct=float(estimate[j]+radius),cost_pct=fee))
        fold_reports.append(dict(fold=fold,fit_last=str(data.iloc[fit[-1]].timestamp),weight_first=str(data.iloc[weight[0]].timestamp),
                                 calibration_first=str(data.iloc[cal[0]].timestamp),test_first=str(data.iloc[test[0]].timestamp),test_last=str(data.iloc[test[-1]].timestamp),
                                 weights=dict(zip(families,map(float,weights))),temperature=t,independent_test_samples=len(test)))
        last=(trained,weights,t,radius,fit,weight,cal,test)
    result_metrics=metrics([r['probabilities'] for r in rows],np.array([r['close_return_pct'] for r in rows]),[r['estimate_pct'] for r in rows],[r['baseline'] for r in rows])
    result_metrics['interval_80_coverage']=float(np.mean([r['low_pct']<=r['close_return_pct']<=r['high_pct'] for r in rows]))
    cost_known=all(r['cost_pct'] is not None for r in rows)
    strategy=strategy_summary(rows) if cost_known else dict(trades=0,reason='Historical fee schedule missing; net results withheld')
    qualified=bool(result_metrics['samples']>=60 and result_metrics['brier']<result_metrics['baseline_brier'] and result_metrics['mae_pct']<result_metrics['flat_mae_pct'] and result_metrics['ece']<=.1 and .7<=result_metrics['interval_80_coverage']<=.9 and strategy.get('trades',0)>=30 and (strategy.get('net_edge_lower_pct') or -1)>0)
    # Production refit uses all currently matured labels, with separate earlier
    # weight and later calibration windows. Final tests above remain untouched.
    width=max(40,int(n*.12));a=n-2*width;b=n-width
    fit=np.arange(a-horizon);weight=np.arange(a,b-horizon);cal=np.arange(b,n)
    trained=[];wp=[];cp=[];cr=[];lp=[];lr=[]
    for family in families:
        classifier,regressor=models(family)
        classifier.fit(x[fit],classes(y[fit]));regressor.fit(x[fit],y[fit])
        trained.append((classifier,regressor));wp.append(probs(classifier,x[weight]));cp.append(probs(classifier,x[cal]));cr.append(regressor.predict(x[cal]));lp.append(probs(classifier,x[-1:]));lr.append(regressor.predict(x[-1:]))
    weights,_=ensemble_weights(wp,classes(y[weight]))
    t=fit_temperature(np.average(cp,axis=0,weights=weights),classes(y[cal]))
    current=temperature(np.average(lp,axis=0,weights=weights),t)[0]
    prediction=float(np.average(lr,axis=0,weights=weights)[0])
    radius=float(np.quantile(np.abs(y[cal]-np.average(cr,axis=0,weights=weights)),min(1,np.ceil((len(cal)+1)*.8)/len(cal)),method='higher'))
    provenance=request.get('provenance',{})
    qualified=qualified and all(provenance.get(k) for k in ('verified','adjustments_verified','point_in_time_universe'))
    run_id=digest(dict(request=request,data_hash=hashlib.sha256(Path(request['candles']).read_bytes()).hexdigest(),created=datetime.now(timezone.utc).isoformat()))[:24]
    artifact_dir=Path(request['artifact_dir'])/run_id
    artifact_dir.mkdir(parents=True,exist_ok=False)
    artifacts={}
    explanations={}
    import shap
    for family,(classifier,regressor) in zip(families,trained):
        for task,model in [('classifier',classifier),('regressor',regressor)]:
            suffix='json' if family=='xgboost' else 'txt' if family=='lightgbm' else 'cbm'
            path=artifact_dir/f'{family}_{task}.{suffix}'
            if family=='lightgbm': model.booster_.save_model(str(path))
            else: model.save_model(str(path))
            artifacts[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            values=np.asarray(shap.TreeExplainer(regressor).shap_values(x[-1:]))[0]
            from src.quant.validation import FEATURES
            explanations[family]=dict(feature_contributions_pct=dict(zip(FEATURES,map(float,values))),expected_value=float(np.asarray(shap.TreeExplainer(regressor).expected_value).ravel()[0]),method='SHAP TreeExplainer on return regressor; not causal')
        except Exception as exc: explanations[family]=dict(available=False,reason=str(exc)[:300])
    report=dict(schema=1,run_id=run_id,instrument=request['instrument'],created_at=datetime.now(timezone.utc).isoformat(),data_asof=str(data.iloc[-1].timestamp),
                horizon=horizon,timeframe='1 day',reference_price=float(data.iloc[-1].close),probabilities=current.tolist(),probability_order=['DOWN','FLAT','UP'],
                estimate_pct=prediction,low_pct=prediction-radius,high_pct=prediction+radius,metrics=result_metrics,strategy=strategy,folds=fold_reports,
                model_weights=dict(zip(families,map(float,weights))),calibration_temperature=t,calibration='Chronological temperature scaling',
                validated_oos=qualified,decision='NO TRADE',provenance=provenance,rows=rows,explanations=explanations,artifacts=artifacts,
                warnings=['Research estimates are not promises.','Current-symbol single-stock testing cannot establish survivorship-free universe performance.',
                          'Corporate-action and point-in-time provenance must be verified before trade qualification.','80% conformal range has no guaranteed coverage under market drift.'],
                packages={p:md.version(p) for p in ('numpy','pandas','scikit-learn','xgboost','lightgbm','catboost','shap')},elapsed_seconds=time.monotonic()-started)
    (artifact_dir/'report.json').write_text(canonical(report),encoding='utf-8')
    return report


def research(request):
    """Fixed allowlist Optuna exploration. Final chronological test is excluded."""
    import optuna
    frame=pd.read_parquet(request['candles']).sort_values('timestamp').reset_index(drop=True)
    x,y,_,_=dataset(frame,int(request.get('horizon',5)))
    valid=np.isfinite(y);x,y=x[valid],y[valid]
    horizon=int(request.get('horizon',5))
    development_end=int(len(y)*.6)
    fit_end=int(development_end*.7)-horizon
    if fit_end<200: raise ValueError('Insufficient development history')
    def objective(trial):
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=80,max_depth=trial.suggest_int('max_depth',2,4),learning_rate=trial.suggest_float('learning_rate',.02,.1),n_jobs=2,random_state=17)
        model.fit(x[:fit_end],classes(y[:fit_end]))
        p=probs(model,x[fit_end+horizon:development_end:horizon]);labels=classes(y[fit_end+horizon:development_end:horizon])
        return float(np.mean(np.sum((p-np.eye(3)[labels])**2,axis=1)))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=17))
    study.optimize(objective,n_trials=min(10,max(1,int(request.get('trials',5)))),timeout=90)
    return dict(best_development_brier=study.best_value,parameters=study.best_params,trials=len(study.trials),final_test_used=False,
                status='Challenger proposal only; requires a new frozen validation run and explicit promotion',development_end=development_end)


def _run_unlocked():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    try:
        raw=Path(args.input).read_text(encoding='utf-8')
        if len(raw)>100_000: raise ValueError('Request too large')
        request=json.loads(raw)
        if request.get('action','train')=='train': result=train(request)
        elif request.get('action')=='research': result=research(request)
        elif request.get('action')=='lstm':
            from src.quant.deep import lstm_job
            result=lstm_job(request)
        elif request.get('action')=='chronos':
            from src.quant.deep import chronos_job
            result=chronos_job(request)
        elif request.get('action')=='finbert':
            from src.quant.adapters import finbert
            result=finbert(request['headlines'],request['model_folder'],request['at'],noncommercial=bool(request.get('noncommercial')))
            result.update(model='FinBERT',model_id='ProsusAI/finbert',instrument=request['instrument'],created_at=datetime.now(timezone.utc).isoformat(),data_asof=max(h['published_at'] for h in request['headlines']))
            folder=Path(request['artifact_dir'])/('finbert_'+digest(result)[:20]);folder.mkdir(parents=True,exist_ok=False)
            (folder/'report.json').write_text(canonical(result),encoding='utf-8')
        elif request.get('action')=='drift':
            from src.quant.research import drift
            result=drift(request['errors'])
        elif request.get('action')=='qlib':
            from src.quant.adapters import qlib_readback
            data=qlib_readback(request['qlib_folder'],request['instrument'])
            result=dict(framework='Microsoft Qlib',rows=len(data),last_close=float(data['$close'].iloc[-1]),last_volume=float(data['$volume'].iloc[-1]),
                        region='Indian calendar and instrument data; data-only upstream provider profile',qualified_for_backtest=False)
        else: raise ValueError('Unsupported worker action')
        output=dict(ok=True,result=result)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        output=dict(ok=False,error=f'{type(exc).__name__}: {exc}')
    path=Path(args.output);tmp=path.with_suffix('.tmp');tmp.write_text(canonical(output),encoding='utf-8');tmp.replace(path)
    return 0 if output['ok'] else 1


def main():
    from src.intelligence.daily.state import ResearchLock,BusyError
    try:
        with ResearchLock():return _run_unlocked()
    except BusyError as exc:
        p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--output');args=p.parse_args()
        Path(args.output).write_text(canonical(dict(ok=False,error=str(exc))),encoding='utf-8');return 1


if __name__=='__main__': sys.exit(main())
