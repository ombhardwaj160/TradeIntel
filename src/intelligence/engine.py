"""Reproducible shared-stock experiments, isolated from the previous test."""
from datetime import datetime,timezone
from pathlib import Path
import gc,json
import numpy as np
import pandas as pd
from src.intelligence.models import SharedModels,FROZEN_PARAMS
from src.intelligence.features import BASE_FEATURES
from src.intelligence.validation import chronological_folds,binary_metrics
from src.intelligence.statistics import block_bootstrap_ci,block_sign_pvalue,deflated_sharpe,probability_backtest_overfit
from src.intelligence.backtest import simulate


def json_value(value):
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.floating):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,(pd.Timestamp,Path)):return str(value)
    raise TypeError(type(value).__name__)


def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,default=json_value,indent=2,allow_nan=False),encoding='utf-8')


def development_panel(panel,policy,horizon=5):
    cutoff=pd.Timestamp(policy['development_end'],tz='Asia/Kolkata')+pd.Timedelta(days=1)
    end=pd.to_datetime(panel.event_end,utc=True);fixed_end=pd.to_datetime(panel[f'fixed_end_{horizon}'],utc=True)
    ok=(panel.origin_time<cutoff)&(end<cutoff)&(fixed_end<cutoff)&panel.target_before_stop.notna()&panel.net_return_pct.notna()&panel[f'fixed_return_{horizon}'].notna()
    p=panel.loc[ok].copy().sort_values(['origin_time','instrument']).reset_index(drop=True);p['fixed_return']=p[f'fixed_return_{horizon}']
    p['label_end']=pd.concat([pd.to_datetime(p.event_end,utc=True),pd.to_datetime(p[f'fixed_end_{horizon}'],utc=True)],axis=1).max(axis=1)
    if not len(p):raise ValueError('No development outcomes before quarantine')
    return p


def feature_list(training):
    return [f for f in BASE_FEATURES if training[f].notna().mean()>.8 and training[f].nunique()>1]


def bounded_fit(training,maximum_rows=200000):
    if len(training)<=maximum_rows:return training
    result=training.groupby('instrument',group_keys=False,sort=False,observed=True).sample(frac=maximum_rows/len(training),random_state=17)
    if len(result)>maximum_rows:result=result.sample(n=maximum_rows,random_state=17)
    return result.sort_values(['origin_time','instrument'])


def confidence_gate(frame):
    return frame.primary_signal&(frame.p_target>=.55)&(frame.p_meta>=.55)&(frame.expected_net>0)&(frame.low>0)&~frame.ood&(frame.disagreement<=.1)


def evaluation(frame,frequency):
    b=binary_metrics(frame.p_target,frame.target_before_stop,frequency)
    actual=frame.fixed_return.to_numpy();forecast=frame.expected_close_return.to_numpy()
    b.update(close_direction_accuracy=float(((forecast>0)==(actual>0)).mean()),zero_forecast_mae=float(np.abs(actual).mean()),close_return_mae=float(np.abs(actual-forecast).mean()),
             net_return_mae=float(np.abs(frame.net_return_pct-frame.expected_net).mean()),conformal_coverage=float(((frame.net_return_pct>=frame.low)&(frame.net_return_pct<=frame.high)).mean()),
             mean_interval_width_pct=float((frame.high-frame.low).mean()),ood_rate=float(frame.ood.mean()),independent_dates=int(frame.origin_time.nunique()),stocks=int(frame.instrument.nunique()))
    if 'baseline_close_frequency' in frame:b['close_baseline_accuracy']=float(((frame.baseline_close_frequency.to_numpy()>=.5)==(actual>0)).mean())
    daily=frame.assign(brier_advantage=(frequency-frame.target_before_stop)**2-(frame.p_target-frame.target_before_stop)**2).groupby('origin_time').brier_advantage.mean()
    b['brier_advantage_interval']=block_bootstrap_ci(daily);b['brier_advantage_pvalue']=block_sign_pvalue(daily);b['selective_risk']=[]
    for threshold in (.4,.5,.55,.6,.7):
        mask=(frame.p_target>=threshold)&~frame.ood
        b['selective_risk'].append(dict(threshold=threshold,coverage=float(mask.mean()),events=int(mask.sum()),target_rate=float(frame.loc[mask,'target_before_stop'].mean()) if mask.any() else None,mean_net_return_pct=float(frame.loc[mask,'net_return_pct'].mean()) if mask.any() else None))
    b['rank_ic']={}
    for column in ('rank_lightgbm','rank_xgboost','expected_net'):
        ranked=frame[['origin_time',column,'net_return_pct']].copy();ranked[[column,'net_return_pct']]=ranked.groupby('origin_time')[[column,'net_return_pct']].rank()
        correlations=ranked.groupby('origin_time')[[column,'net_return_pct']].corr().iloc[0::2,1].to_numpy();b['rank_ic'][column]=block_bootstrap_ci(correlations)
    return b


def run_study(panel,policy,folder,horizon=5,maximum_rows=200000,fold_count=3,resume=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=development_panel(panel,policy,horizon);folds=list(chronological_folds(p,folds=fold_count));predictions=[];records=[]
    features=feature_list(p.iloc[folds[0].fit]);frozen=dict(features=features,parameters=FROZEN_PARAMS,horizon=horizon,policy_hash=policy['sha256'],gate='p>=.55/meta>=.55/net>0/CQR lower>0/not OOD/disagreement<=.1',maximum_training_rows=maximum_rows)
    if resume and json.loads((folder/'frozen_spec.json').read_text())!=frozen:raise ValueError('Cannot resume a changed frozen specification')
    write_json(folder/'frozen_spec.json',frozen)
    for number,fold in ([] if resume else enumerate(folds)):
        print('Fitting shared fold',number+1,'of',len(folds),'stocks',p.iloc[fold.fit].instrument.nunique(),flush=True)
        model=SharedModels(features).fit(bounded_fit(p.iloc[fold.fit],maximum_rows));model.calibrate(p.iloc[fold.weight],p.iloc[fold.calibration],p.iloc[fold.conformal])
        test=p.iloc[fold.test].copy();pred=model.predict(test)
        for key in pred:test[key]=pred[key]
        test['baseline_frequency']=model.training_frequency;test['baseline_close_frequency']=float((p.iloc[fold.fit].fixed_return>0).mean());test['fold']=number
        metrics=evaluation(test,model.training_frequency);model.save(folder/f'fold_{number}')
        record=dict(fold=number,boundaries=fold.boundaries,metrics=metrics,ensemble=model.weight_report,calibration=model.calibration_comparison)
        records.append(record);predictions.append(test);write_json(folder/f'fold_{number}/evaluation.json',record)
        print('Fold',number+1,'Brier',metrics['brier'],'baseline',metrics['baseline_brier'],'direction',metrics['close_direction_accuracy'],flush=True)
        del model;gc.collect()
    if resume:
        result=pd.read_parquet(folder/'development_predictions.parquet');records=[json.loads((folder/f'fold_{i}/evaluation.json').read_text()) for i in range(fold_count)]
        result['baseline_close_frequency']=result.fold.map({i:float((p.iloc[f.fit].fixed_return>0).mean()) for i,f in enumerate(folds)})
    else:
        result=pd.concat(predictions).sort_values(['origin_time','instrument']).reset_index(drop=True);result.to_parquet(folder/'development_predictions.parquet',index=False)
    metrics=evaluation(result,result.baseline_frequency.to_numpy());strategies={}
    gates={'shared_abstention':confidence_gate,'momentum':lambda x:x.ret20>0,'mean_reversion':lambda x:x.ret5<0,'market_relative':lambda x:x.market_relative20>0,'sector_relative':lambda x:x.sector_relative20>0}
    scores={'shared_abstention':'expected_net','momentum':'ret20','mean_reversion':'reversion_score','market_relative':'market_relative20','sector_relative':'sector_relative20'};result['reversion_score']=-result.ret5
    for name,gate in gates.items():
        strategies[name]=simulate(result,panel,scores[name],gate);write_json(folder/(name+'_portfolio.json'),strategies[name])
    matrix=pd.DataFrame({name:pd.Series({r['date']:r['return_pct'] for r in value['daily']}) for name,value in strategies.items()}).fillna(0.)
    sharpes=[float(s.mean()/s.std(ddof=1)) for _,s in matrix.items() if s.std(ddof=1)>0]
    diagnostic=dict(pbo=probability_backtest_overfit(matrix.to_numpy()),deflated_sharpe=deflated_sharpe(matrix.shared_abstention.to_numpy(),sharpes))
    report=dict(schema=1,id=folder.name,created_at=datetime.now(timezone.utc).isoformat(),horizon=horizon,model='Shared LightGBM/XGBoost + ranking + meta + quantiles',
        development_rows=len(p),development_stocks=int(p.instrument.nunique()),development_dates=int(p.origin_time.nunique()),features=features,folds=records,metrics=metrics,
        portfolios={k:v['metrics'] for k,v in strategies.items()},selection_diagnostics=diagnostic,latest_data=str(panel.origin_time.max()),
        qualified=False,decision='NO TRADE',qualification_failures=['Untouched future holdout has no matured predictions','Historical membership/delisted coverage is unverified','Provider-adjusted history lacks complete independent corporate-action reconciliation','Spread, impact and brokerage remain scenario assumptions'],
        old_reliance_test_used=False,survivorship_control='Current-universe research only; qualification blocked',
        conformal_caveat='Pooled-event CQR is a marginal diagnostic; dependent stock/time outcomes do not guarantee live 80% coverage',policy=policy)
    write_json(folder/'report.json',report);return report
