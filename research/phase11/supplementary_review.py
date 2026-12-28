"""Read-only paired critic and probability review on the registered zero-fit dates."""
import os
import sys

from acquire_phase11 import APP, HERE


def main():
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[variable]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(2*2**30)

    import numpy as np
    import pandas as pd
    from phase11_metrics import interval
    from phase11_panel import DESIGN,read,verify,write_json

    design=read(DESIGN)
    panel=read(HERE/'PHASE11_PANEL_RECEIPT.json')
    start,stop=design['zero_fit_origins']
    frame=pd.read_parquet(verify(panel['path'],panel['sha256']),filters=[('slot','>=',start),('slot','<',stop)],
                          columns=['slot','v2_order','critic_pass','actual_1','v2_logistic_control','v2_xgboost',
                                   'trend','volatility','signal_ranker_factor','signal_low_vol_liquidity'])
    frame=frame.dropna(subset=['actual_1']).copy()
    top=frame[frame.v2_order.le(20)]
    strict=top[top.critic_pass].groupby('slot').actual_1.mean()
    baseline=top.groupby('slot').actual_1.mean().reindex(strict.index)
    delta=(strict-baseline).reindex(range(start,stop))
    summary=dict(critic=dict(matched_dates=len(strict),gross_strict=float(strict.mean()),gross_unfiltered=float(baseline.mean()),
                             matched_delta=float(delta.mean()),delta_ci5=interval(delta,5),delta_ci10=interval(delta,10)),
                 phase11_learning_status='diagnostic_only',job=job.status())
    day_scores=[]
    for slot,piece in frame.groupby('slot',sort=True):
        y=piece.actual_1
        base=piece.signal_low_vol_liquidity.corr(y,method='spearman')
        blended=piece.signal_ranker_factor.corr(y,method='spearman')
        day_scores.append((slot,blended-base))
    change=pd.DataFrame(day_scores,columns=['slot','change']).set_index('slot').change.reindex(range(start,stop))
    summary['blend']=dict(paired_deltas_mean=float(change.mean()),ci5=interval(change,5),ci10=interval(change,10))
    frame['actual_up']=frame.actual_1.gt(0)
    frame['weight']=1/frame.groupby('slot').slot.transform('size')
    frame['band']=np.minimum(9,np.floor(frame.v2_logistic_control*10).astype(int))
    calibration=[]
    for band,group in frame.groupby('band',sort=True):
        w=group.weight
        predicted=float(np.average(group.v2_logistic_control,weights=w))
        observed=float(np.average(group.actual_up,weights=w))
        calibration.append(dict(lower=int(band)/10,count=len(group),dates=int(group.slot.nunique()),
                                predicted=predicted,observed=observed,absolute_gap=abs(predicted-observed),weight=float(w.sum())))
    summary['calibration']=dict(bins=calibration,ece=float(sum(row['absolute_gap']*row['weight'] for row in calibration)/frame.weight.sum()))
    mistakes=[]
    for (trend,volatility),group in frame.groupby(['trend','volatility'],sort=True):
        w=group.weight
        up=group.v2_logistic_control.ge(.5)
        y=group.actual_up
        mistakes.append(dict(trend=trend,volatility=volatility,origins=int(group.slot.nunique()),eligible=len(group),
                             predicted_up=float(np.average(up,weights=w)),actual_up=float(np.average(y,weights=w)),
                             false_not_up=int((~up&y).sum()),false_up=int((up&~y).sum())))
    summary['direction_regime_diagnostics']=mistakes
    write_json(HERE/'PHASE11_PAIRED_CRITIC_AND_CALIBRATION.json',summary)
    print({k:summary[k] for k in ('critic','blend','job')},flush=True)


if __name__=='__main__':
    main()
