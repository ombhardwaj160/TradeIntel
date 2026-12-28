"""Read-only diagnostics of probabilities from the authenticated V3 artifact."""
import sys
from pathlib import Path

from feature_study import APP, HERE, P11, put, read, verify, np, pd
from phase11_metrics import interval, number
from src.intelligence.research_job_guard import ResearchJob


def describe(frame):
    bins=np.linspace(0,1,11)
    data=frame.assign(weight=1/frame.groupby('slot').slot.transform('size'))
    data['bin']=pd.cut(data.probability,bins,include_lowest=True,labels=False)
    curve=[]
    for group,rows in data.groupby('bin',sort=True):
        w=rows.weight
        curve.append(dict(bin=int(group),rows=len(rows),mass=float(w.sum()/data.weight.sum()),
                          predicted=float(np.average(rows.probability,weights=w)),
                          observed=float(np.average(rows.up,weights=w))))
    threshold=[]
    for cut in (.40,.45,.50,.55,.60):
        days=[]
        from sklearn.metrics import balanced_accuracy_score
        for _,g in data.groupby('slot',sort=True):
            y=g.up
            p=g.probability
            if y.nunique()==2:
                days.append((p.ge(cut).mean(),(p.ge(cut)==y).mean(),balanced_accuracy_score(y,p.ge(cut))))
        avg=np.asarray(days).mean(axis=0)
        threshold.append(dict(cut=cut,called_up=float(avg[0]),accuracy=float(avg[1]),balanced_accuracy=float(avg[2])))
    daily=data.groupby('slot').apply(lambda g: pd.Series(dict(up=g.up.mean(),predicted=g.probability.mean(),
        brier=((g.probability-g.up)**2).mean(),score_std=g.probability.std())),include_groups=False)
    return dict(dates=len(daily),rows=len(data),summary={k:number(v) for k,v in daily.mean().items()},
                brier_ci5=interval(daily.brier,5),curve=curve,
                ece=sum(x['mass']*abs(x['predicted']-x['observed']) for x in curve),
                score_quantiles={str(q):float(data.probability.quantile(q)) for q in (.01,.05,.50,.95,.99)},
                threshold_sensitivity=threshold,regimes=[
                    dict(trend=trend,volatility=vol,dates=int(g.slot.nunique()),
                         called_up=float(np.average(g.probability.ge(.5),weights=g.weight)),
                         actual_up=float(np.average(g.up,weights=g.weight)),
                         brier=float(np.average((g.probability-g.up)**2,weights=g.weight)))
                    for (trend,vol),g in data.groupby(['trend','volatility'])])


def main():
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    job=ResearchJob(4*2**30)
    import joblib
    receipt=read(P11/'V3_TRAINING_RECEIPT.json')
    spec=read(verify(P11/'V3_MODEL_PROTOCOL.json',receipt['protocol_sha256']))
    parent=Path(receipt['research_dir'])
    model=joblib.load(verify(parent/'v3_logistic.joblib',receipt['artifact_hashes']['v3_logistic']))
    t=read(parent/'v3_logistic_transform.json')
    fields=t['fields']
    available=verify(spec['dataset']['path'],spec['dataset']['sha256'])
    data=pd.read_parquet(available,columns=list(dict.fromkeys([*fields,'session','slot','actual_1','trend','volatility'])))
    output={}
    for name,pin in spec['evidence']['partitions'].items():
        g=data[data.session.isin(pin['dates']) & data.actual_1.notna()].copy()
        g=g[g.groupby('slot').actual_1.transform('size').ge(100)]
        x=g[fields].replace([np.inf,-np.inf],np.nan)
        x.loc[:,[f for f in fields if t['missing_features'][f]]]=np.nan
        z=(x.fillna(pd.Series(t['median']))-pd.Series(t['center']))/pd.Series(t['scale'])
        matrix=np.column_stack((z[fields],x[fields].isna())).astype(np.float32)
        output[name]=describe(g.assign(probability=model.predict_proba(matrix)[:,1],up=g.actual_1.gt(0)))
    assert abs(output['eval']['summary']['brier']-.2591305758454802)<1e-12
    put(HERE/'CALIBRATION_DIAGNOSTICS.json',dict(partitions=output,fit_attempts=0,thresholds_selected=0,
                                                used_for_feature_selection=False,job=job.status()))


if __name__=='__main__':
    main()
