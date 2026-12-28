"""Natural-frequency metrics, date blocks and honest selective coverage."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix


def block_interval(values,repetitions=400,block=20,seed=20261201):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if len(a)<50:return dict(lower=None,upper=None,independent_dates=len(a),reason='At least50 decision dates required')
    rng=np.random.default_rng(seed);start=rng.integers(0,len(a),size=(repetitions,int(np.ceil(len(a)/block))))
    index=(start[:,:,None]+np.arange(block))%len(a);means=a[index.reshape(repetitions,-1)[:,:len(a)]].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975]);return dict(lower=float(lo),upper=float(hi),independent_dates=len(a),block_sessions=block,repetitions=repetitions)


def probability_report(frame,y,p,threshold=.5,selected=None):
    y=np.asarray(y,int);p=np.asarray(p,float);valid=np.isfinite(p);pred=p>=threshold
    if not valid.all():raise ValueError('Missing probabilities cannot be silently counted as .5')
    pr,rc,_,support=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    actual=frame.actual.to_numpy(float) if 'actual' in frame else np.zeros(len(y))
    dates=pd.DataFrame(dict(date=frame.origin_time.to_numpy(),correct=pred==y,brier=(p-y)**2))
    daily=dates.groupby('date',sort=True).agg({'correct':'mean','brier':'mean'})
    bins=[]
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        mask=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        if mask.any():bins.append(dict(lower=float(lo),upper=float(hi),n=int(mask.sum()),mean_probability=float(p[mask].mean()),actual_up_fraction=float(y[mask].mean())))
    selected=np.ones(len(y),bool) if selected is None else np.asarray(selected,bool)
    return dict(rows=len(y),independent_dates=int(frame.origin_time.nunique()),accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),up_precision=float(pr[1]),up_recall=float(rc[1]),down_precision=float(pr[0]),down_recall=float(rc[0]),confusion_matrix_notup_up=confusion_matrix(y,pred,labels=[0,1]).tolist(),roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,pr_auc=float(average_precision_score(y,p)) if y.sum() else None,brier=float(brier_score_loss(y,p)),decision_date_brier=float(daily.brier.mean()),decision_date_accuracy=float(daily.correct.mean()),prediction_coverage=1.,selected_coverage=float(selected.mean()),selected_rows=int(selected.sum()),selected_accuracy=float((pred[selected]==y[selected]).mean()) if selected.any() else None,abstained_rows=int((~selected).sum()),raw_errors_among_abstained=int((pred[~selected]!=y[~selected]).sum()),date_accuracy_interval=block_interval(daily.correct),date_brier_interval=block_interval(daily.brier),calibration=bins,mean_probability=float(p.mean()),predicted_up_fraction=float(pred.mean()),actual_up_fraction=float(y.mean()),prediction_probability_std=float(p.std()),mean_actual_return_pct=float(actual.mean()))


def selective_thresholds(frame,y,p,levels=(.6,.7,.8,.9)):
    y=np.asarray(y,int);p=np.asarray(p,float);confidence=np.maximum(p,1-p);out={}
    population=pd.DataFrame({'date':frame.origin_time.to_numpy(),'up':y}).groupby('date').up.mean()
    population=np.maximum(population,1-population)
    for level in levels:
        chosen=None
        for threshold in [.5,.55,.6,.65,.7,.75,.8,.85,.9,.95]:
            mask=confidence>=threshold
            if mask.sum()<500 or mask.mean()<.05:continue
            d=pd.DataFrame({'date':frame.origin_time.to_numpy()[mask],'correct':(p[mask]>=.5)==y[mask]}).groupby('date').correct.mean()
            ci=block_interval(d)
            gain=block_interval(d-population.reindex(d.index))
            if ci['lower'] is not None and ci['lower']>=level and gain['lower'] is not None and gain['lower']>0:
                chosen=dict(probability_confidence=threshold,calibration_accuracy=float(d.mean()),date_lower_bound=ci['lower'],majority_baseline_gain_lower=gain['lower'],calibration_dates=len(d),calibration_coverage=float(mask.mean()));break
        out[str(level)]=chosen
    return out


def evaluate_selective(frame,y,p,thresholds):
    out={}
    for level,rule in thresholds.items():
        mask=np.maximum(p,1-p)>=rule['probability_confidence'] if rule else np.zeros(len(p),bool)
        r=probability_report(frame,y,p,selected=mask);out[level]=dict(threshold_rule=rule,coverage=r['selected_coverage'],accuracy=r['selected_accuracy'],selected_rows=r['selected_rows'],abstained_rows=r['abstained_rows'],raw_errors_among_abstained=r['raw_errors_among_abstained'],note='Unqualified target accuracy is unavailable; no retrospective threshold search on validation or forward outcomes.')
    return out


def paired_date_test(frame,y,baseline,challenger):
    y=np.asarray(y);gain=(np.asarray(baseline)-y)**2-(np.asarray(challenger)-y)**2
    daily=pd.DataFrame({'date':frame.origin_time.to_numpy(),'gain':gain}).groupby('date').gain.mean().to_numpy()
    ci=block_interval(daily);rng=np.random.default_rng(20261201);centered=daily-daily.mean();n=len(daily)
    if n<50:return dict(mean_brier_gain=float(gain.mean()),interval=ci,p_value=None)
    starts=rng.integers(0,n,size=(400,int(np.ceil(n/20))));ix=(starts[:,:,None]+np.arange(20))%n
    null=centered[ix.reshape(400,-1)[:,:n]].mean(axis=1)
    p=float((1+(null>=daily.mean()).sum())/401)
    return dict(mean_brier_gain=float(gain.mean()),interval=ci,p_value=p)


def holm_flags(tests):
    eligible=sorted([(k,v['p_value']) for k,v in tests.items() if v['p_value'] is not None],key=lambda x:x[1]);alive=True
    for rank,(key,p) in enumerate(eligible):
        alpha=.05/(len(eligible)-rank);alive=alive and p<=alpha
        tests[key]['holm_significant']=bool(alive);tests[key]['holm_cutoff']=alpha
        tests[key]['accepted_incremental_value']=bool(alive and tests[key]['interval']['lower'] is not None and tests[key]['interval']['lower']>0)
    return tests
