"""Declared, resumable research batch; no old-final selection or promotion."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,gc
import numpy as np
import pandas as pd
from src.intelligence.selective.data import read_panel,root,marks
from src.intelligence.selective.features import FEATURES,TASKS,target,task_mask
from src.intelligence.selective.models import ProbabilityModel,AdaptiveMixture,FAMILIES
from src.intelligence.selective.validation import folds,probability_metrics,selective_evidence
from src.intelligence.selective.portfolio import simulate
from src.intelligence.engine import write_json,bounded_fit
from src.intelligence.statistics import block_bootstrap_ci,holm_adjust


def _curve(frame,prediction,y,horizon,thresholds,universe_count=None):
    rows=[]
    for t in thresholds:
        r=selective_evidence(frame,prediction,y,t,horizon);mask=r.pop('selected_mask');r['universe_coverage']=r['selected']/max(1,universe_count or len(frame));r['meaningful_sample']&=r['universe_coverage']>=.01
        reproduction=[]
        if 'fold' in frame:
            for number in sorted(frame.fold.unique()):
                section=frame.fold.eq(number).to_numpy();known=section&mask&np.isfinite(np.asarray(y));all_known=section&np.isfinite(np.asarray(y));accuracy=float(np.asarray(y)[known].mean()) if known.any() else None;baseline=float(np.asarray(y)[all_known].mean()) if all_known.any() else None
                reproduction.append(dict(fold=int(number),events=int(known.sum()),dates=int(frame.loc[known,'origin_time'].nunique()),accuracy=accuracy,baseline=baseline))
        supported=[f for f in reproduction if f['dates']>=20];r['temporal_reproduction']=len(supported)>=2 and all(f['accuracy']>f['baseline'] for f in supported);r['folds']=reproduction;r['qualifies_accuracy_claim']&=r['meaningful_sample'] and r['temporal_reproduction'];rows.append(r)
    return rows


def _threshold(frame,pred,y,horizon,thresholds):
    rows=[];chosen=None
    for t in thresholds:
        mask=(pred.p.to_numpy()>=t)&~pred.ood.to_numpy()&(pred.expected_net.to_numpy()>0)
        r=selective_evidence(frame,pred.p,y,t,horizon,gate=mask);r.pop('selected_mask');selected=frame.loc[mask&frame.net_return_pct.notna()];daily=selected.groupby('origin_time',observed=True).net_return_pct.mean();r['net_event_interval']=block_bootstrap_ci(daily,block=max(20,horizon));rows.append(r)
        if chosen is None and r['meaningful_sample'] and r['accuracy_interval'].get('lower',-1)>=.6 and r['accuracy_gain'].get('lower',-1)>0 and r['net_event_interval'].get('lower',-1)>0:chosen=t
    return dict(selected=chosen,curves=rows,fit_only_on_earlier_threshold_partition=True,qualification=False)


def _market_model(train,calibration,conformal,test,names,parameters,horizon,folder=None):
    features=[n for n in names if n in ('market_ret1','market_ret5','market_ret20','market_vol20','breadth_above20','breadth_advancers','hmm_risk_off','hmm_risk_on','hmm_high_vol','india_vix','india_vix_change','us_ret1','us_ret5','vix_change')]
    frames=[f.drop_duplicates('origin_time').copy() for f in (train,calibration,conformal,test)]
    try:
        model=ProbabilityModel('statistical',parameters,features,horizon).fit(frames[0],(frames[0].label_market_return>0).astype(float).where(frames[0].label_market_return.notna()))
        model.calibrate(frames[1],(frames[1].label_market_return>0).astype(float).where(frames[1].label_market_return.notna()))
        values=model.predict(frames[-1]).p;lookup=pd.Series(values.to_numpy(),index=frames[-1].origin_time)
        if folder is not None:model.save(folder)
        return test.origin_time.map(lookup).to_numpy(),dict(available=True,fit_unique_dates=len(frames[0]),probability_is_market_direction_not_stock_direction=True)
    except ValueError as exc:return np.full(len(test),np.nan),dict(available=False,reason=str(exc))


def _source_spec(policy):
    folder=root();paths=[folder/'research_data'/f'labels_{h}d.parquet' for h in policy['horizons']]+[folder/'research_data/extra_features.parquet',folder/'research_data/market_context.parquet',folder/'research_data/reference_nifty50.parquet']
    if (folder/'reports/LABEL_BUILD.json').stat().st_mtime<(folder/'research_data/reference_nifty50.parquet').stat().st_mtime:raise ValueError('Label rebuild is not complete for the extended reference')
    files={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths};return dict(policy=policy,files=files,features=FEATURES,validation=dict(folds=3,test_dates=100,weight_dates=100,calibration_dates=100,conformal_dates=100,threshold_dates=300,embargo_sessions=60,purge_maximum_horizon=60),source='Pinned Phase 3 stock features plus separately versioned extended benchmark',threshold_policy='First predeclared threshold meeting earlier date-block precision/net/baseline requirements; otherwise abstain',old_final_used_for_selection=False)


def run_batch(run_name='phase4_v1',horizons=None,specialists=True):
    if not run_name.replace('_','').isalnum():raise ValueError('Invalid local run name')
    folder=root();policy=json.loads((folder/'phase4_policy.json').read_text());destination=folder/'studies'/run_name;destination.mkdir(parents=True,exist_ok=True);spec=_source_spec(policy);frozen=folder/'reports/FROZEN_STUDY_SPEC.json'
    if frozen.exists() and json.loads(frozen.read_text())!=spec:raise ValueError('Frozen data/specification changed; retain the run and create an explicitly versioned protocol')
    write_json(frozen,spec);write_json(destination/'spec.json',spec);records=[]
    for h in (horizons or policy['horizons']):
        output=destination/f'{h}d';output.mkdir(exist_ok=True)
        if (output/'report.json').exists():records.append(json.loads((output/'report.json').read_text()));continue
        p=read_panel(h);partitions=list(folds(p));first=bounded_fit(p.iloc[partitions[0].fit],policy['maximum_training_rows']);names=[n for n in FEATURES if first[n].notna().mean()>.5 and first[n].nunique()>2];write_json(output/'feature_spec.json',dict(names=names,chosen_from_first_fit_only=True));del first
        predictions=[];family_predictions={k:[] for k in FAMILIES};fold_reports=[]
        for number,fold in enumerate(partitions):
            sub=output/f'fold_{number}';sub.mkdir(exist_ok=True)
            if (sub/'result.json').exists():
                predictions.append(pd.read_parquet(sub/'predictions.parquet'));fold_reports.append(json.loads((sub/'result.json').read_text()))
                for kind in FAMILIES:family_predictions[kind].append(pd.read_parquet(sub/(kind+'.parquet')))
                continue
            train=bounded_fit(p.iloc[fold.fit],policy['maximum_training_rows']);weight=p.iloc[fold.weight];cal=p.iloc[fold.calibration];con=p.iloc[fold.conformal];threshold=p.iloc[fold.threshold];test=p.iloc[fold.test].copy();models=[];family_metrics={}
            print('Core',h,'session fold',number+1,'train',len(train),'test',len(test),flush=True)
            for family in FAMILIES:
                if (folder/'worker_stop.flag').exists():raise InterruptedError('Stopped at a safe model boundary; completed folds are retained')
                print('Classifier',family,flush=True);model=ProbabilityModel(family,policy['parameters'],names,h).fit(train,target(train,'profit'),fit_net=family=='lightgbm');model.calibrate(cal,target(cal,'profit'),con,target(con,'profit'));models.append(model)
                pred=model.predict(test);metrics=probability_metrics(pred.p,target(test,'profit'),test,model.frequency);family_metrics[family]=metrics
                saved=test[['instrument','origin_time','source_version','label_available','label_profit','net_return_pct']].copy();saved['p']=pred.p.to_numpy();saved['ood']=pred.ood.to_numpy();saved['baseline_frequency']=model.frequency;saved['fold']=number;saved.to_parquet(sub/(family+'.parquet'),index=False);family_predictions[family].append(saved)
            mixture=AdaptiveMixture(models).fit_weights(weight,target(weight,'profit')).calibrate(cal,target(cal,'profit'),con,target(con,'profit'));mix_threshold=mixture.predict(threshold);choice=_threshold(threshold,mix_threshold,target(threshold,'profit'),h,policy['confidence_thresholds']);pred=mixture.predict(test)
            barrier=ProbabilityModel('lightgbm',policy['parameters'],names,h).fit(train,target(train,'target_before_stop'));barrier.calibrate(cal,target(cal,'target_before_stop'),con,target(con,'target_before_stop'));pred['p_target']=barrier.predict(test).p.to_numpy()
            market,market_report=_market_model(train,cal,con,test,names,policy['parameters'],h,sub/'market');pred['p_market']=market
            for key in pred:test[key]=pred[key].to_numpy()
            test['baseline_frequency']=models[0].frequency;test['fold']=number;test['selected_threshold']=choice['selected'];test['research_candidate']=False if choice['selected'] is None else (test.p>=choice['selected'])&~test.ood&(test.expected_net>0)
            test['hierarchical_confirmation']=test.research_candidate&(test.p_market>=.55)&(test.market_relative20>0)&(test.sector_relative20>0)&(test.rvol20>=1)&(test.trend20>0)&(test.weekly_trend>0)&(test.net_low>0)&(test.disagreement<=.1)
            test['strict_gate']=test.hierarchical_confirmation&(test.p_target>=.55)&test.positive_set&~test.negative_set
            mixture.save(sub/'mixture');barrier.save(sub/'barrier');reloaded=AdaptiveMixture.load(sub/'mixture').predict(test.iloc[:40]);error=float(np.max(abs(reloaded.p.to_numpy()-test.p.iloc[:40].to_numpy())))
            if error>1e-9:raise ValueError('Native probability round trip failed')
            record=dict(fold=number,boundaries=fold.boundaries,metrics=probability_metrics(test.p,target(test,'profit'),test,models[0].frequency),families=family_metrics,threshold_selection=choice,market=market_report,weights=mixture.weights,model_probability_correlations=mixture.correlations,agreement_is_not_independent_evidence=True,roundtrip_max_error=error,qualified=False)
            test.to_parquet(sub/'predictions.parquet',index=False);write_json(sub/'result.json',record);predictions.append(test);fold_reports.append(record)
            del train,weight,cal,con,threshold,test,models,mixture,barrier,pred,mix_threshold;gc.collect()
        combined=pd.concat(predictions).sort_values(['origin_time','instrument']).reset_index(drop=True);combined.to_parquet(output/'predictions.parquet',index=False);overall=probability_metrics(combined.p,target(combined,'profit'),combined,combined.baseline_frequency.to_numpy());curves=_curve(combined,combined.p,target(combined,'profit'),h,policy['confidence_thresholds']);family_reports={}
        for kind,items in family_predictions.items():
            result=pd.concat(items).reset_index(drop=True);family_reports[kind]=probability_metrics(result.p,result.label_profit,result,result.baseline_frequency.to_numpy())
        universe=marks(combined.origin_time.min(),combined.event_end.max());portfolios={};combined['reversion_score']=-combined.ret5
        strategies={'strict_existing_gates':('expected_net',lambda d:d.strict_gate),'earlier_selected_threshold':('p',lambda d:d.research_candidate),'hierarchical':('p',lambda d:d.hierarchical_confirmation),'fixed_70pct_research':('p',lambda d:(d.p>=.7)&~d.ood),'momentum':('ret20',lambda d:d.ret20>0),'mean_reversion':('reversion_score',lambda d:d.ret5<0),'market_relative':('market_relative20',lambda d:d.market_relative20>0),'sector_relative':('sector_relative20',lambda d:d.sector_relative20>0)}
        for name,(score,gate) in strategies.items():
            print('Portfolio',h,name,flush=True);portfolio=simulate(combined,universe,score,gate);write_json(output/(name+'_portfolio.json'),portfolio);portfolios[name]=portfolio['metrics']
        result=dict(id=f'{run_name}_{h}d',created_at=datetime.now(timezone.utc).isoformat(),horizon=h,metrics=overall,families=family_reports,selective_curves=curves,portfolios=portfolios,folds=fold_reports,stocks=int(p.instrument.nunique()),total_eligible_origins=len(p),qualified=False,retrospective_only=True,policy_hash=policy['sha256'],point_in_time_membership_verified=False,costs_are_scenario=True)
        write_json(output/'report.json',result);records.append(result);write_json(folder/'reports/CORE_RESULTS.json',dict(records=records,qualified=False));print('Completed horizon',h,overall.get('auc'),overall.get('accuracy'),flush=True)
        del p,combined,predictions,family_predictions,universe;gc.collect()
    if specialists:run_specialists(destination,policy)
    return records


def run_specialists(destination,policy):
    output=Path(destination)/'specialists';output.mkdir(exist_ok=True);p=read_panel(5);partitions=list(folds(p));names=json.loads((Path(destination)/'5d/feature_spec.json').read_text())['names'];records=[]
    for task in TASKS:
        if task=='profit':continue
        path=output/(task+'.json')
        if path.exists():records.append(json.loads(path.read_text()));continue
        predictions=[];fold_reports=[]
        for number,fold in enumerate(partitions):
            print('Specialist',task,'fold',number+1,flush=True)
            data={stage:p.iloc[getattr(fold,stage)] for stage in ('fit','calibration','conformal','test')};data={k:v.loc[task_mask(v,task)].copy() for k,v in data.items()}
            try:
                train=bounded_fit(data['fit'],policy['maximum_training_rows']);model=ProbabilityModel('lightgbm',policy['parameters'],names,5).fit(train,target(train,task));model.calibrate(data['calibration'],target(data['calibration'],task),data['conformal'],target(data['conformal'],task));test=data['test'];pred=model.predict(test);test['p']=pred.p.to_numpy();test['truth']=target(test,task);test['baseline_frequency']=model.frequency;test['fold']=number;predictions.append(test);model.save(output/task/f'fold_{number}');fold_reports.append(dict(fold=number,metrics=probability_metrics(test.p,test.truth,test,model.frequency),boundaries=fold.boundaries));del model
            except ValueError as exc:fold_reports.append(dict(fold=number,available=False,reason=str(exc),boundaries=fold.boundaries))
            gc.collect()
        if predictions:
            test=pd.concat(predictions).sort_values(['origin_time','instrument']).reset_index(drop=True);test[['instrument','origin_time','p','truth','baseline_frequency','fold','label_available','net_return_pct']].to_parquet(output/(task+'.parquet'),index=False);metrics=probability_metrics(test.p,test.truth,test,test.baseline_frequency.to_numpy());curves=_curve(test,test.p,test.truth,5,policy['confidence_thresholds'],universe_count=sum(len(f.test) for f in partitions))
        else:metrics=dict(available=False,reason='No sufficiently supported specialised folds');curves=[]
        r=dict(task=task,horizon=5,metrics=metrics,selective_curves=curves,folds=fold_reports,qualified=False,label_definition='Future daily response after a pre-open decision. Gap tasks refer to the prior observed daily gap, not an unavailable intraday opening forecast. Volatility/outperformance accuracy is not profitable-trade accuracy.');write_json(path,r);records.append(r)
    all_curves=[c for r in records for c in r['selective_curves']];adjusted=holm_adjust([c['gain_pvalue'] if c['gain_pvalue'] is not None else 1. for c in all_curves])
    for c,q in zip(all_curves,adjusted):c['gain_holm_pvalue']=float(q);c['qualifies_accuracy_claim']&=q<.05
    write_json(root()/'reports/SPECIALIST_RESULTS.json',dict(records=records,multiple_testing='Holm across every declared specialist confidence threshold; all failures retained',qualified=False));return records
