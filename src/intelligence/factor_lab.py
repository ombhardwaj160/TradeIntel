"""Predefined factors, interactions, temporal reproduction and family correction."""
import numpy as np
import pandas as pd
from src.intelligence.alpha_features import ALPHA
from src.intelligence.alpha_research import rank_correlations,read_panel
from src.intelligence.statistics import block_bootstrap_ci,block_sign_pvalue,holm_adjust
from src.intelligence.engine import write_json


PAIRS=[('volume_shock','ret5'),('compression5_20','market_relative20'),('gap_today','rsi14'),('ret1','rvol20'),('sector_relative20','liquidity_change'),('lead_lag_us1','us_stock_corr60'),('momentum_acceleration','vol_expansion'),('proxy_vwap20_deviation','volume_price_divergence')]


def run(panel,cutoff,output):
    p=read_panel(panel,cutoff);dates=sorted(p.origin_time.unique())[-480:];p=p[p.origin_time>=dates[0]].copy();boundary=dates[-120]
    names=[f for f in ALPHA if f in p and p[f].notna().mean()>.5 and p[f].nunique()>2];x=p[names].copy();spec={f:f for f in names}
    for a,b in PAIRS:
        if a in x and b in x:
            # Percentile scaling is decision-date-only, never full-sample scaling.
            key=a+' * '+b;x[key]=(p.groupby('origin_time',observed=True)[a].rank(pct=True)-.5)*(p.groupby('origin_time',observed=True)[b].rank(pct=True)-.5);spec[key]=[a,b]
    records=[];fit=(p.origin_time<boundary)&(p.label_end_20<boundary);test=(p.origin_time>=boundary)&(p.label_end_20<pd.Timestamp(cutoff));daily_series={}
    for name in x:
        print('Factor',name,flush=True)
        ic=rank_correlations(p.loc[fit],x.loc[fit,name],p.loc[fit,'label_market_residual_1']);held=rank_correlations(p.loc[test],x.loc[test,name],p.loc[test,'label_market_residual_1']);daily_series[name]=ic
        regimes={}
        for regime in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
            mask=fit&(p[regime]>.5);series=rank_correlations(p.loc[mask],x.loc[mask,name],p.loc[mask,'label_market_residual_1']);regimes[regime]=block_bootstrap_ci(series)
        decay={str(h):float(rank_correlations(p.loc[fit],x.loc[fit,name],p.loc[fit,f'label_market_residual_{h}']).mean()) for h in (1,5,20)}
        records.append(dict(name=name,specification=spec[name],rank_ic=block_bootstrap_ci(ic),pvalue=block_sign_pvalue(ic) or 1.,reproduction=block_bootstrap_ci(held),decay=decay,regimes=regimes))
    adjusted=holm_adjust([r['pvalue'] for r in records]);retained=[]
    corr=pd.DataFrame(daily_series).corr()
    for r,q in zip(records,adjusted):
        r['holm_pvalue']=float(q);m=r['rank_ic'].get('mean',0);h=r['reproduction'].get('mean',0);stable=all(v.get('mean',0)*m>=0 for v in r['regimes'].values() if v.get('available'))
        redundant=[n for n in retained if abs(corr.loc[r['name'],n])>.9]
        replicated=(r['reproduction'].get('lower',-1)>0 if m>0 else r['reproduction'].get('upper',1)<0)
        r['retained_for_future_research']=bool(q<.05 and m*h>0 and replicated and stable and not redundant);r['redundant_with']=redundant;r['orientation']=int(np.sign(m))
        if r['retained_for_future_research']:retained.append(r['name'])
    result=dict(factors=len(records),records=records,retained=retained,development_cutoff=str(cutoff),development_dates=len(dates),resource_limit='480 latest pre-final decision dates; an initial unbounded full-history run was stopped for resource use',reproduction_start=str(boundary),not_inserted_into_frozen_models=True,historical_membership_verified=False,unavailable_factors=['Opening range without intraday history','Institutional identity from OHLCV','Historical timestamp-verified announcements/delivery/options positioning'],warning='Retrospective factor evidence on current liquid survivors; not independent forward qualification')
    write_json(output,result);return result
