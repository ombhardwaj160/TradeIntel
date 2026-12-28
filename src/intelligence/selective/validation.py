"""Five separated stages, horizon-aware purging and date-block selective evidence."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,precision_score,recall_score
from src.intelligence.statistics import block_bootstrap_ci,block_sign_pvalue
from src.intelligence.validation import binary_metrics


@dataclass
class Fold:
    fit: np.ndarray
    weight: np.ndarray
    calibration: np.ndarray
    conformal: np.ndarray
    threshold: np.ndarray
    test: np.ndarray
    boundaries: dict


def folds(p,number=3,test_dates=100,window=100,embargo=60,maximum_horizon=60,threshold_window=300):
    times=pd.DatetimeIndex(sorted(p.origin_time.unique()));first=len(times)-number*test_dates;gap=embargo+maximum_horizon
    for i in range(number):
        t=first+i*test_dates;starts=[];end=t
        for j in range(4):
            end-=gap;start=end-(threshold_window if j==0 else window);starts.append((start,end));end=start
        starts=starts[::-1];fit_end=starts[0][0]-gap
        if fit_end<200:raise ValueError(f'Need at least {number*test_dates+4*window+5*gap+200} daily dates for separated 60-session research')
        def window_indices(start,end,next_start):
            available=times[next_start-embargo];return np.flatnonzero((p.origin_time>=times[start])&(p.origin_time<times[end])&(p.label_end<available))
        stages=[]
        for j,(start,end) in enumerate(starts):stages.append(window_indices(start,end,starts[j+1][0] if j<3 else t))
        fit=np.flatnonzero((p.origin_time<times[fit_end])&(p.label_end<times[starts[0][0]-embargo]));test=np.flatnonzero((p.origin_time>=times[t])&(p.origin_time<=times[min(t+test_dates-1,len(times)-1)]))
        boundaries=dict(fit_end=str(times[fit_end]),weight_start=str(times[starts[0][0]]),calibration_start=str(times[starts[1][0]]),conformal_start=str(times[starts[2][0]]),threshold_start=str(times[starts[3][0]]),test_start=str(times[t]),test_end=str(times[min(t+test_dates-1,len(times)-1)]),embargo_sessions=embargo,maximum_label_sessions=maximum_horizon)
        yield Fold(fit,*stages,test,boundaries)


def probability_metrics(p,y,frame,training_frequency):
    p=np.asarray(p,float);y=np.asarray(y,float);valid=np.isfinite(p)&np.isfinite(y);yy=y[valid].astype(int);pp=p[valid];d=frame.loc[valid]
    if not len(yy):return dict(available=False,forecast_count=len(frame),observed=0,missing=len(frame))
    prior=np.asarray(training_frequency)
    if prior.ndim:prior=prior[valid]
    m=binary_metrics(pp,yy,prior);m.update(available=True,forecast_count=len(frame),observed=len(yy),missing=int((~valid).sum()),independent_dates=int(d.origin_time.nunique()),positive_rate=float(yy.mean()),always_positive_accuracy=float(yy.mean()),always_negative_accuracy=float(1-yy.mean()),balanced_accuracy=float(balanced_accuracy_score(yy,pp>=.5)) if len(np.unique(yy))==2 else None,precision=float(precision_score(yy,pp>=.5,zero_division=0)) if (pp>=.5).any() else None,recall=float(recall_score(yy,pp>=.5,zero_division=0)) if yy.any() else None,auc=float(roc_auc_score(yy,pp)) if len(np.unique(yy))==2 else None)
    return m


def selective_evidence(frame,prediction,y,threshold,horizon,gate=None):
    p=np.asarray(prediction,float);y=np.asarray(y,float);chosen=(p>=threshold)&np.isfinite(p)
    if gate is not None:chosen&=np.asarray(gate,bool)
    measured=chosen&np.isfinite(y);f=frame.copy();f['_truth']=y;f['_selected']=measured
    daily_all=f.groupby('origin_time',observed=True)._truth.mean();selected=f.loc[measured].groupby('origin_time',observed=True)._truth.agg(['sum','count','mean'])
    dates=sorted(frame.origin_time.unique());block=max(20,int(horizon));mean=float(y[measured].mean()) if measured.any() else None;interval=dict(available=False,reason='Insufficient independent date blocks');gain=dict(available=False,reason='Insufficient independent date blocks');pvalue=None
    if len(selected)>=max(40,2*block):
        counts=selected['count'].reindex(dates,fill_value=0).to_numpy();success=selected['sum'].reindex(dates,fill_value=0).to_numpy();baseline=np.nan_to_num(daily_all.reindex(dates).to_numpy())*counts;rng=np.random.default_rng(47);ratios=[];gains=[]
        for _ in range(600):
            starts=rng.integers(0,len(dates),size=int(np.ceil(len(dates)/block)));idx=((starts[:,None]+np.arange(block))%len(dates)).ravel()[:len(dates)];den=counts[idx].sum()
            if den:ratios.append(float(success[idx].sum()/den));gains.append(float((success[idx]-baseline[idx]).sum()/den))
        if len(ratios)>=500:
            interval=dict(available=True,mean=mean,lower=float(np.quantile(ratios,.025)),upper=float(np.quantile(ratios,.975)),dates=len(dates),block=block,method='Calendar-date moving-block ratio bootstrap of selected successes/counts')
            gain=dict(available=True,mean=float((success-baseline).sum()/counts.sum()),lower=float(np.quantile(gains,.025)),upper=float(np.quantile(gains,.975)),block=block)
        pvalue=block_sign_pvalue(success-baseline,block=block)
    selected_dates=len(selected);coverage=float(chosen.mean()) if len(chosen) else 0.;blocks=selected_dates//max(1,int(horizon));meaningful=bool(measured.sum()>=100 and selected_dates>=60 and blocks>=5 and coverage>=.01 and not (chosen&~np.isfinite(y)).any())
    return dict(threshold=float(threshold),forecast_count=len(frame),selected=int(chosen.sum()),observed=int(measured.sum()),missing_selected=int((chosen&~np.isfinite(y)).sum()),coverage=coverage,accuracy=mean,independent_dates=selected_dates,nonoverlapping_horizon_blocks=blocks,accuracy_interval=interval,matched_same_date_all_stock_baseline=float(daily_all.reindex(selected.index).mean()) if selected_dates else None,accuracy_gain= gain,gain_pvalue=pvalue,meaningful_sample=meaningful,qualifies_accuracy_claim=bool(meaningful and gain.get('lower',-1)>0),selected_mask=chosen)
