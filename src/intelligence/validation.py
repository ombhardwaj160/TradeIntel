"""Date-grouped purging, embargo and probability/interval calibration."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.isotonic import IsotonicRegression


@dataclass(frozen=True)
class Fold:
    fit: np.ndarray
    weight: np.ndarray
    calibration: np.ndarray
    conformal: np.ndarray
    test: np.ndarray
    boundaries: dict


def chronological_folds(panel,folds=3,test_dates=100,window_dates=60,embargo=20):
    """All stocks on one timestamp stay together. Purge by actual label ends."""
    origin=pd.to_datetime(panel.origin_time,utc=True)
    ends=pd.to_datetime(panel['label_end'] if 'label_end' in panel else panel.event_end,utc=True)
    times=pd.DatetimeIndex(sorted(origin.dropna().unique()))
    need=folds*test_dates+3*window_dates+embargo*4+200
    if len(times)<need:raise ValueError(f'Need at least {need} distinct decision dates; have {len(times)}')
    first=len(times)-folds*test_dates
    for fold in range(folds):
        t=first+fold*test_dates;c=t-window_dates-embargo;p=c-window_dates-embargo;w=p-window_dates-embargo
        if w-embargo<200:raise ValueError('Too little history after purging and embargo')
        def between(a,b):
            cutoff=times[b-embargo] if b-embargo>=a else times[a]
            return np.flatnonzero((origin>=times[a])&(origin<times[b])&(ends<cutoff)&ends.notna())
        fit=np.flatnonzero((origin<times[w-embargo])&(ends<times[w-embargo])&ends.notna())
        weight=between(w,p)
        calibration=between(p,c)
        conformal=between(c,t)
        test=np.flatnonzero((origin>=times[t])&(origin<=times[min(len(times)-1,t+test_dates-1)])&ends.notna())
        if any(len(v)<30 for v in (fit,weight,calibration,conformal,test)):raise ValueError('Insufficient events in a chronological partition')
        yield Fold(fit,weight,calibration,conformal,test,dict(fit_end=str(times[w-embargo]),weight_start=str(times[w]),calibration_start=str(times[p]),conformal_start=str(times[c]),test_start=str(times[t]),test_end=str(times[min(len(times)-1,t+test_dates-1)]),embargo_dates=embargo))


class BinaryCalibration:
    def __init__(self,method='temperature'):
        if method not in ('temperature','isotonic'):raise ValueError('Unknown calibration method')
        self.method=method;self.temperature=None;self.isotonic=None

    def fit(self,p,y):
        p=np.clip(np.asarray(p,float),1e-6,1-1e-6);y=np.asarray(y,int)
        if len(y)<50 or len(np.unique(y))!=2:raise ValueError('Calibration needs 50 observations and both outcomes')
        if self.method=='temperature':
            grid=np.geomspace(.5,6,41)
            losses=[]
            for t in grid:
                q=expit(logit(p)/t);losses.append(-np.mean(y*np.log(q)+(1-y)*np.log(1-q)))
            self.temperature=float(grid[int(np.argmin(losses))])
        else:self.isotonic=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(p,y)
        return self

    def predict(self,p):
        p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
        if self.method=='temperature':
            if self.temperature is None:raise ValueError('Calibrator is not fitted')
            return expit(logit(p)/self.temperature)
        if self.isotonic is None:raise ValueError('Calibrator is not fitted')
        return self.isotonic.predict(p)

    def state(self):
        return dict(method=self.method,temperature=self.temperature,
                    x=self.isotonic.X_thresholds_.tolist() if self.isotonic else None,
                    y=self.isotonic.y_thresholds_.tolist() if self.isotonic else None)


def conformal_radius(actual,estimate,coverage=.8):
    scores=np.abs(np.asarray(actual,float)-np.asarray(estimate,float))
    scores=scores[np.isfinite(scores)]
    if len(scores)<50:raise ValueError('50 separate conformal observations required')
    q=min(1.,np.ceil((len(scores)+1)*coverage)/len(scores))
    return float(np.quantile(scores,q,method='higher'))


def binary_metrics(probability,labels,baseline):
    p=np.clip(np.asarray(probability,float),1e-8,1-1e-8);y=np.asarray(labels,int)
    base=np.broadcast_to(np.asarray(baseline,float),p.shape)
    bins=[]
    for low in np.arange(0,1,.1):
        m=(p>=low)&(p<(low+.1) if low<.9 else p<=1)
        if m.any():bins.append(dict(lower=float(low),n=int(m.sum()),predicted=float(p[m].mean()),observed=float(y[m].mean())))
    return dict(n=len(y),brier=float(np.mean((p-y)**2)),baseline_brier=float(np.mean((base-y)**2)),
                accuracy=float(((p>=.5)==y).mean()),baseline_accuracy=float(((base>=.5)==y).mean()),
                logloss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
                ece=float(sum(r['n']*abs(r['predicted']-r['observed']) for r in bins)/len(y)),calibration_bins=bins)
