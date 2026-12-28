"""Observed market context and explicitly descriptive pattern comparisons."""
import numpy as np
import pandas as pd
from src.intelligence.features import stock_features


def market_snapshot(latest):
    if latest.empty:return dict(available=False,reason='No observed cross-section')
    sectors=latest.groupby('sector').agg(stocks=('instrument','nunique'),return_5=('ret5','mean'),return_20=('ret20','mean'),relative_20=('market_relative20','mean'),above_20=('above20','mean'),relative_volume=('rvol20','median')).sort_values('relative_20',ascending=False).reset_index()
    return dict(available=True,asof=str(latest.origin_time.max()),coverage=int(latest.instrument.nunique()),above20=float(latest.above20.mean()),advancing=float((latest.ret1>0).mean()),
                sectors=sectors.to_dict('records'),regime={k:float(latest[k].dropna().iloc[0]) if latest[k].notna().any() else None for k in ('hmm_risk_off','hmm_risk_on','hmm_high_vol')},
                caveat='Breadth and sector rotation cover the downloaded current research pool, not all exchange listings. HMM states are regime probabilities, not probabilities of stock gains.')


def analogues(frame,horizon=5,maximum=8):
    """Match trailing features; only already matured, spaced analogues are shown."""
    features=stock_features(frame);keys=['return_vol5','return_vol20','trend20','vol_ratio','rvol20','drawdown60']
    if len(frame)<300:return dict(available=False,reason='At least 300 observed daily bars required')
    past=features.iloc[200:-max(20,horizon)].copy();past=past.dropna(subset=keys)
    if len(past)<60:return dict(available=False,reason='Too few complete historical patterns')
    center=past[keys].median();scale=(past[keys].quantile(.75)-past[keys].quantile(.25)).clip(lower=.01)
    last=features[keys].iloc[-1]
    if last.isna().any():return dict(available=False,reason='Current trailing pattern has missing inputs')
    distance=np.sqrt(np.square((past[keys]-last)/scale).mean(axis=1));chosen=[]
    for index in distance.sort_values().index:
        if any(abs(index-item['index'])<20 for item in chosen):continue
        change=float((frame.close.iloc[index+horizon]/frame.close.iloc[index]-1)*100)
        chosen.append(dict(index=int(index),date=str(frame.timestamp.iloc[index]),distance=float(distance.loc[index]),subsequent_return_pct=change))
        if len(chosen)>=maximum:break
    return dict(available=True,rows=chosen,note='Descriptive historical similarities only; selected-neighbour outcomes are not validated prediction probabilities or a backtest.')


def correlations(archive,instrument,pool,maximum=10):
    data={}
    for row in pool:
        ident=row['instrument'];frame,_=archive.load(ident)
        if len(frame)>=80:data[ident]=frame.set_index('timestamp').close.pct_change().tail(60)
    if instrument not in data:
        frame,_=archive.load(instrument)
        if len(frame)<80:return []
        data[instrument]=frame.set_index('timestamp').close.pct_change().tail(60)
    p=pd.DataFrame(data);values=p.corr(min_periods=40)[instrument].drop(instrument).dropna()
    return [dict(instrument=k,correlation=float(v)) for k,v in values.reindex(values.abs().sort_values(ascending=False).index).head(maximum).items()]


def event_reactions(archive,instrument):
    """Use actual source events; refuse a forward event model without known times."""
    rows=archive.events('corporate_action',instrument)
    verified=[r for r in rows if r['verified_publication']]
    return dict(records=len(rows),verified_publication_records=len(verified),predictive_model_available=False,
                reason='No sufficiently long, timestamp-verified earnings/announcement history for leakage-safe event-reaction training',
                evidence=[dict(effective_at=r['effective_at'],observed_at=r['observed_at'],published_at=r['published_at'],source=r['source'],**r['payload']) for r in rows[-15:]])
