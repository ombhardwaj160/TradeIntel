"""Forward-only HMM states and prefix-only structural break analysis."""
import logging
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def emission_log_density(value,means,variances):
    variances=np.maximum(variances,1e-6)
    return -.5*np.sum(np.log(2*np.pi*variances)+(value-means)**2/variances,axis=1)


def filtered_states(values,minimum=252,window=500,refit=63):
    """Never call a full-series smoothed HMM posterior on evaluation data."""
    from hmmlearn.hmm import GaussianHMM
    values=np.asarray(values,float);result=np.full((len(values),3),np.nan)
    model=None;order=None;alpha=None;last=-refit;failures=[]
    logging.getLogger('hmmlearn').setLevel(logging.ERROR)
    for i in range(len(values)):
        if not np.isfinite(values[i]).all():continue
        if i>=minimum and i-last>=refit:
            past=values[max(0,i-window):i];past=past[np.isfinite(past).all(axis=1)]
            if len(past)<minimum:continue
            center=past.mean(axis=0);scale=np.maximum(past.std(axis=0),1e-6)
            try:
                candidate=GaussianHMM(n_components=3,covariance_type='diag',n_iter=40,tol=.01,min_covar=.001,random_state=17).fit((past-center)/scale)
                if not np.isfinite(candidate.transmat_).all():raise ValueError('HMM transition estimates are nonfinite')
                model=candidate;last=i
                variances=np.diagonal(model.covars_,axis1=1,axis2=2)
                means=model.means_
                # Labels reflect fitted state means, not stock-up probabilities.
                high=int(np.argmax(means[:,1]));other=[k for k in range(3) if k!=high]
                bear,bull=sorted(other,key=lambda k:means[k,0]);order=[bear,bull,high]
                alpha=np.log(np.maximum(model.startprob_,1e-12))
                for observed in ((past-center)/scale):
                    alpha=emission_log_density(observed,means,variances)+logsumexp(alpha[:,None]+np.log(np.maximum(model.transmat_,1e-12)),axis=0)
                    alpha-=logsumexp(alpha)
            except (ValueError,np.linalg.LinAlgError) as exc:
                failures.append(dict(index=i,reason=str(exc)));model=None;last=i;continue
        if model is not None:
            alpha=emission_log_density((values[i]-center)/scale,means,variances)+logsumexp(alpha[:,None]+np.log(np.maximum(model.transmat_,1e-12)),axis=0)
            alpha-=logsumexp(alpha);result[i]=np.exp(alpha)[order]
    return result,failures


def market_regimes(frame):
    d=frame.copy();r=d.close.pct_change()*100;vol=r.rolling(20).std()
    states,failures=filtered_states(np.column_stack([r,vol]))
    return pd.DataFrame(dict(origin_time=d.origin_time,hmm_risk_off=states[:,0],hmm_risk_on=states[:,1],hmm_high_vol=states[:,2])),failures


def structural_change(frame,asof=None):
    import ruptures as rpt
    d=frame.copy()
    if asof is not None:d=d[pd.to_datetime(d.timestamp,utc=True)<=pd.Timestamp(asof)]
    if len(d)<120:return dict(available=False,reason='At least 120 observed bars required')
    observed=d.tail(400)
    returns=np.log(observed.close).diff().dropna().to_numpy()
    std=max(float(returns.std()),1e-8)
    points=rpt.Pelt(model='rbf',min_size=20,jump=5).fit(returns[:,None]/std).predict(pen=8)
    changes=[int(p) for p in points if p<len(returns)]
    return dict(available=True,detected_at=str(observed.iloc[-1].timestamp),change_points=[str(observed.iloc[p].timestamp) for p in changes],
                bars_since_latest_change=len(returns)-changes[-1] if changes else None,
                interpretation='Retrospective structural changes detected using this prefix only; never advance knowledge of the change date')
