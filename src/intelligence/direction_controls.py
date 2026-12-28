"""Fixed price/volume control; advanced families are not admitted without replication."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,time
import numpy as np
from src.intelligence.direction_models import FitBudget,BASE
from src.intelligence.direction_research import development_panel,target_frame,partitions,fit_binary,baselines,pnl_report,write
from src.intelligence.direction_metrics import probability_report,selective_thresholds,evaluate_selective


def run(runtime):
    import joblib
    from src.intelligence.direction_models import require_available_budget
    require_available_budget(runtime,6)
    root=Path(runtime);folder=root/'phase6';ident='baseline_control_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S');output=folder/'controls'/ident;output.mkdir(parents=True,exist_ok=False)
    plan=dict(registered_at=datetime.now(timezone.utc).isoformat(),method='Fixed logistic price-and-volume control, no additional recipe search',features=BASE,maximum_fits=6,total_fits_including_original_run=100,original_cap=140,old_final_and_forward_excluded=True,fit_end='2020-12-31',calibration_year=2021,threshold_year=2022,reason='No advanced feature family has replicated qualification. Keep advanced models as unpromoted research comparisons and publish a baseline-only control.',qualification='Selective accuracy must exceed a per-decision-date majority baseline with a positive block-confidence lower bound',live_orders=False,budget_inr=0)
    write(output/'PRE_REGISTRATION.json',plan)
    budget=FitBudget(6,300);p=target_frame(development_panel(root),'close_1');results=[]
    for year,fit,calyear in [(2019,'2017-12-31',2018),(2021,'2019-12-31',2020)]:
        train,cal,conf,test=partitions(p,fit,calyear,year);model=fit_binary('logistic',train,cal,budget,BASE);prob=model.predict(test);rules=selective_thresholds(conf,conf.y,model.predict(conf))
        results.append(dict(validation_year=year,metrics=probability_report(test,test.y,prob),baselines=baselines(train,test),pnl=pnl_report(test,prob),selective=evaluate_selective(test,test.y,prob,rules)))
    train,cal,conf,threshold_data=partitions(p,'2020-12-31',2021,2022);model=fit_binary('logistic',train,cal,budget,BASE);prob=model.predict(threshold_data);rules=selective_thresholds(threshold_data,threshold_data.y,prob)
    positive=float(train.loc[train.y.eq(1),'actual'].mean());negative=float(train.loc[train.y.eq(0),'actual'].mean());cp=model.predict(conf);mu=cp*positive+(1-cp)*negative;radius=float(np.quantile(abs(conf.actual.to_numpy()-mu),min(1.,np.ceil((len(conf)+1)*.8)/len(conf)),method='higher'))
    artifact=dict(target='close_1',kind='logistic_price_volume_control',model=model,thresholds=rules,qualified=False,mean_return_if_up=positive,mean_return_if_notup=negative,return_interval_radius=radius,training_class_frequency=float(train.y.mean()))
    path=output/'MODEL.joblib';joblib.dump(artifact,path,compress=3);sha=hashlib.sha256(path.read_bytes()).hexdigest()
    record=dict(id=ident,path=str(path),sha256=sha,target='close_1',kind=artifact['kind'],qualified=False,feature_admission='BASE ONLY',report_path=str(output/'RESULTS.json'))
    latest=folder/'LATEST_RESEARCH.json';metadata=json.loads(latest.read_text());metadata.setdefault('controls',{})[ident]=record;write(latest,metadata)
    report=dict(id=ident,created_at=datetime.now(timezone.utc).isoformat(),plan=plan,results=results,fit_count=budget.fits,model=record,advanced_features_qualified=[],threshold_rules=rules,qualified=False,forward_accuracy=None)
    write(output/'RESULTS.json',report);return report
