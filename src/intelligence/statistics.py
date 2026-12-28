"""Dependence-aware research statistics; unavailable evidence stays unavailable."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import norm,skew,kurtosis,rankdata


def block_bootstrap_ci(values,block=20,iterations=600,seed=17):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    if len(values)<max(20,2*block):return dict(available=False,reason='Too few independent time blocks')
    rng=np.random.default_rng(seed);means=[]
    block=min(block,len(values))
    for _ in range(iterations):
        start=rng.integers(0,len(values),size=int(np.ceil(len(values)/block)))
        sample=values[(start[:,None]+np.arange(block))%len(values)].ravel()[:len(values)]
        means.append(float(sample.mean()))
    return dict(available=True,mean=float(values.mean()),lower=float(np.quantile(means,.025)),upper=float(np.quantile(means,.975)),
                observations=len(values),block=block,method='Circular moving-block bootstrap over decision dates, not stock rows')


def holm_adjust(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p);adjusted=np.ones(len(p));running=0.
    for rank,index in enumerate(order):
        running=max(running,min(1.,(len(p)-rank)*p[index]));adjusted[index]=running
    return adjusted


def block_sign_pvalue(values,block=20,iterations=4999,seed=17):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if len(x)<max(40,2*block):return None
    rng=np.random.default_rng(seed);observed=abs(float(x.mean()));greater=1
    labels=np.arange(len(x))//block;number=labels[-1]+1
    totals=np.bincount(labels,weights=x)
    for start in range(0,iterations,512):
        signs=rng.choice([-1,1],size=(min(512,iterations-start),number))
        greater+=int((np.abs(signs@totals/len(x))>=observed).sum())
    return float(greater/(iterations+1))


def deflated_sharpe(returns,trial_sharpes):
    r=np.asarray(returns,float);r=r[np.isfinite(r)]
    trial=np.asarray(trial_sharpes,float);trial=trial[np.isfinite(trial)]
    if len(r)<60 or len(trial)<3 or r.std(ddof=1)<=0:return dict(available=False,reason='Need 60 daily returns and >=3 complete trial Sharpe values')
    sr=float(r.mean()/r.std(ddof=1));s=float(skew(r,bias=False));k=float(kurtosis(r,fisher=False,bias=False))
    count=len(trial);gamma=.5772156649015329
    expected=float(trial.std(ddof=1)*((1-gamma)*norm.ppf(1-1/count)+gamma*norm.ppf(1-1/(count*np.e))))
    variance=1-s*sr+(k-1)*sr*sr/4
    if variance<=0:return dict(available=False,reason='Invalid nonnormal Sharpe variance')
    z=(sr-expected)*np.sqrt(len(r)-1)/np.sqrt(variance)
    return dict(available=True,probability=float(norm.cdf(z)),daily_sharpe=sr,selection_benchmark_sharpe=expected,
                trials=count,skew=s,kurtosis=k,method='Deflated probabilistic Sharpe using all supplied complete research trials',
                limitation='Trial correlation and return dependence still require block/forward verification')


def probability_backtest_overfit(return_matrix,blocks=8):
    m=np.asarray(return_matrix,float)
    if m.ndim!=2 or m.shape[0]<80 or m.shape[1]<3 or not np.isfinite(m).all():return dict(available=False,reason='Need aligned complete return histories for >=3 trials and 80 dates')
    if blocks%2:raise ValueError('Use an even number of temporal blocks')
    slices=np.array_split(np.arange(len(m)),blocks);logits=[]
    score=lambda x:np.divide(x.mean(axis=0),x.std(axis=0,ddof=1),out=np.full(x.shape[1],-np.inf),where=x.std(axis=0,ddof=1)>0)
    for selected in combinations(range(blocks),blocks//2):
        fit=np.concatenate([slices[i] for i in selected]);test=np.concatenate([slices[i] for i in range(blocks) if i not in selected])
        inside=score(m[fit]);outside=score(m[test])
        if not np.isfinite(inside).any() or not np.isfinite(outside).any():continue
        winner=int(np.argmax(inside));ranks=rankdata(outside,method='average');relative=float(ranks[winner]/(m.shape[1]+1))
        logits.append(float(np.log(relative/(1-relative))))
    if not logits:return dict(available=False,reason='All trial return series have zero variation')
    return dict(available=True,probability=float(np.mean(np.asarray(logits)<=0)),combinations=len(logits),trials=m.shape[1],
                method='Combinatorially symmetric cross-validation of aligned research strategy returns',
                limitation='Diagnostic of past selection, not permission to reuse an untouched forward holdout')


def return_metrics(daily_returns,trade_returns=None):
    r=np.asarray(daily_returns,float)
    if len(r)==0 or not np.isfinite(r).all():return dict(available=False,reason='Missing daily equity marks; no fabricated profitability metrics')
    trades=np.asarray(trade_returns if trade_returns is not None else [],float)
    curve=np.cumprod(1+r/100);peak=np.maximum.accumulate(np.r_[1.,curve])[1:]
    loss=-trades[trades<0].sum();gain=trades[trades>0].sum()
    return dict(available=True,net_return_pct=float(100*(curve[-1]-1)),maximum_drawdown_pct=float(100*(curve/peak-1).min()),
                annualised_sharpe=float(np.sqrt(252)*r.mean()/r.std(ddof=1)) if len(r)>1 and r.std(ddof=1)>0 else None,
                trades=len(trades),profit_factor=float(gain/loss) if loss>0 else None,
                win_rate=float((trades>0).mean()) if len(trades) else None,
                confidence_interval=block_bootstrap_ci(r),basis='Configured research execution/cost scenario; qualification is separate')
