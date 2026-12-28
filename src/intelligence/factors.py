"""Bounded factor discovery and symbolic regression without generated code."""
from itertools import combinations
import numpy as np
import pandas as pd
from src.intelligence.statistics import holm_adjust,block_sign_pvalue,block_bootstrap_ci


def expression(tree,frame):
    """Interpret a tiny allowlist grammar. Never eval Python or arbitrary text."""
    if not isinstance(tree,dict):raise ValueError('An expression tree is required')
    op=tree.get('op')
    if op=='feature':
        name=tree['name']
        from src.intelligence.features import BASE_FEATURES
        if name not in BASE_FEATURES or name not in frame:raise ValueError('Only declared observed feature columns may be referenced')
        return frame[name].to_numpy(float)
    if op not in ('add','subtract','multiply','divide','tanh','logabs'):raise ValueError('Unsupported symbolic operator')
    a=expression(tree['a'],frame)
    if op=='tanh':return np.tanh(a)
    if op=='logabs':return np.log1p(np.abs(a))
    b=expression(tree['b'],frame)
    if op=='add':return a+b
    if op=='subtract':return a-b
    if op=='multiply':return a*b
    return np.divide(a,b,out=np.full_like(a,np.nan),where=np.abs(b)>.05)


def factor_candidates(names,maximum=80):
    trees=[dict(op='feature',name=n) for n in names]
    priority=[n for n in ('return_vol20','market_relative20','sector_relative20','rvol20','vol_ratio','drawdown60','illiquidity','beta60','rank_momentum') if n in names]
    for a,b in combinations(priority,2):
        for op in ('multiply','subtract','divide'):
            trees.append(dict(op=op,a=dict(op='feature',name=a),b=dict(op='feature',name=b)))
            if len(trees)>=maximum:return trees
    return trees[:maximum]


def daily_ic(frame,value,target):
    temp=pd.DataFrame(dict(time=frame.origin_time,value=np.asarray(value),target=np.asarray(target)))
    temp=temp.replace([np.inf,-np.inf],np.nan).dropna()
    if temp.empty:return pd.DataFrame(columns=['time','ic','rank_ic'])
    groups=temp.groupby('time',sort=True)
    valid=(groups.size()>=10)&(groups.value.nunique()>=2)&(groups.target.nunique()>=2)
    def correlation(a,b):
        centered_a=a-a.groupby(temp.time).transform('mean');centered_b=b-b.groupby(temp.time).transform('mean')
        cross=(centered_a*centered_b).groupby(temp.time).sum()
        denominator=np.sqrt(centered_a.pow(2).groupby(temp.time).sum()*centered_b.pow(2).groupby(temp.time).sum())
        return cross/denominator.replace(0,np.nan)
    pearson=correlation(temp.value,temp.target)
    rank=correlation(groups.value.rank(),groups.target.rank())
    return pd.DataFrame(dict(ic=pearson,rank_ic=rank)).loc[valid].dropna().reset_index()


def _summary(frame,value,target):
    ic=daily_ic(frame,value,target)
    if len(ic)<40:return dict(available=False,dates=len(ic)),ic
    return dict(available=True,dates=len(ic),ic=float(ic.ic.mean()),rank_ic=float(ic.rank_ic.mean()),
                rank_ic_ir=float(ic.rank_ic.mean()/ic.rank_ic.std(ddof=1)) if ic.rank_ic.std(ddof=1)>0 else None,
                pvalue=block_sign_pvalue(ic.rank_ic),interval=block_bootstrap_ci(ic.rank_ic)),ic


def discover_factors(panel,names,cutoff,maximum=80):
    """Search/validate on earlier data only; no outer-test/forward access."""
    d=panel[(panel.origin_time<=pd.Timestamp(cutoff))&panel.net_return_pct.notna()].copy()
    dates=sorted(d.origin_time.unique())
    if len(dates)<160:raise ValueError('At least 160 prior decision dates required for factor discovery')
    boundary=dates[int(len(dates)*.65)]
    fit_end=dates[max(0,int(len(dates)*.65)-20)]
    fit=d[d.origin_time<fit_end];check=d[d.origin_time>=boundary]
    # Temporal event purging before the validation boundary.
    fit=fit[(fit['label_end'] if 'label_end' in fit else fit.event_end)<fit_end]
    results=[];stored={};candidates=factor_candidates(names,maximum)
    for index,tree in enumerate(candidates):
        f=expression(tree,fit);v=expression(tree,check)
        train,_=_summary(fit,f,fit.net_return_pct)
        validation,ic=_summary(check,v,check.net_return_pct)
        record=dict(id=f'factor_{index:03d}',expression=tree,train=train,validation=validation,retained=False,
                    cost_basis='Target is return after the declared fee/spread/impact scenario',reason='Insufficient independent observations')
        if train.get('available') and validation.get('available'):
            sign=1 if train['rank_ic']>=0 else -1
            record['direction']=sign
            record['reason']='Pending multiple-testing and redundancy controls'
            record['regime_stability']={}
            if 'hmm_risk_on' in check:
                for label,mask in [('risk_on',check.hmm_risk_on>.5),('risk_off',check.hmm_risk_off>.5),('high_vol',check.hmm_high_vol>.5)]:
                    summary,_=_summary(check[mask],v[mask.to_numpy()],check.loc[mask,'net_return_pct'])
                    record['regime_stability'][label]=summary
            stored[record['id']]=(np.asarray(f),np.asarray(v),ic)
        results.append(record)
    eligible=[r for r in results if r['validation'].get('pvalue') is not None and r['train'].get('available')]
    adjusted=holm_adjust([r['validation']['pvalue'] for r in eligible])
    retained=[]
    for r,p in sorted(zip(eligible,adjusted),key=lambda z:abs(z[0]['train']['rank_ic']),reverse=True):
        r['holm_pvalue']=float(p)
        same_sign=r['train']['rank_ic']*r['validation']['rank_ic']>0
        if not same_sign:r['reason']='Rejected: training edge reversed in separate chronological validation';continue
        if p>.05:r['reason']='Rejected: fails Holm multiple-testing correction';continue
        values=stored[r['id']][0]
        redundant=False
        for kept in retained:
            other=stored[kept['id']][0];valid=np.isfinite(values)&np.isfinite(other)
            if valid.sum()>50 and abs(np.corrcoef(values[valid],other[valid])[0,1])>.9:
                r['reason']='Rejected: redundant with '+kept['id'];redundant=True;break
        if redundant:continue
        r['retained']=True;r['reason']='Passed chronological development IC, Holm and training-only redundancy controls; forward qualification still pending'
        retained.append(r)
    return dict(candidates=len(candidates),retained=len(retained),records=results,fit_end=str(fit.origin_time.max()),validation_end=str(check.origin_time.max()),
                symbolic_regression='Bounded enumeration of interpreted feature expressions; no AI-generated code is executed',
                forward_test_used=False,qualified=False,multiple_testing='Holm family-wise correction of block sign-test p-values')


def factor_decay(panel,name,horizons=(1,5,20)):
    rows=[]
    for h in horizons:
        target='fixed_return_'+str(h)
        if target not in panel:rows.append(dict(horizon=h,available=False,reason='Observed matured horizon labels missing'));continue
        d=panel.copy()
        end='fixed_end_'+str(h)
        if end in d:d=d[pd.to_datetime(d[end],utc=True)<=pd.to_datetime(d.origin_time,utc=True).max()]
        summary,_=_summary(d,d[name],d[target]);rows.append(dict(horizon=h,**summary))
    return rows
