"""Actual timestamped depth/tape analytics, kept separate from OHLCV proxies."""
import numpy as np
import pandas as pd


def book(snapshot, now, maximum_age_seconds=15):
    if not snapshot:return dict(available=False,reason='No authenticated order-book snapshot')
    if not snapshot.get('source'):raise ValueError('A sourced order book is required')
    stamp=pd.Timestamp(snapshot['timestamp']);now=pd.Timestamp(now)
    if stamp.tzinfo is None or now.tzinfo is None:raise ValueError('Timezone-aware feed timestamps required')
    age=(now-stamp).total_seconds()
    if age<0 or age>maximum_age_seconds:return dict(available=False,reason='Future or stale order-book snapshot',age_seconds=age)
    bid=np.asarray(snapshot.get('bids',[]),float);ask=np.asarray(snapshot.get('asks',[]),float)
    if bid.ndim!=2 or ask.ndim!=2 or bid.shape[1]!=2 or ask.shape[1]!=2 or not np.isfinite(np.r_[bid.ravel(),ask.ravel()]).all() or (bid<=0).any() or (ask<=0).any():raise ValueError('Positive observed [price, quantity] depth required')
    best_bid=float(bid[:,0].max());best_ask=float(ask[:,0].min())
    if best_bid>best_ask:raise ValueError('Crossed order book')
    b=bid[:,1].sum();a=ask[:,1].sum();mid=(best_bid+best_ask)/2
    return dict(available=True,source=snapshot['source'],timestamp=stamp.isoformat(),age_seconds=age,bid=best_bid,ask=best_ask,spread_inr=best_ask-best_bid,spread_bps=10000*(best_ask-best_bid)/mid,depth_imbalance=float((b-a)/(b+a)),levels=min(len(bid),len(ask)),note='Observed displayed depth; cancellation/spoofing and execution remain unverified')


def tape(trades,now,maximum_age_seconds=15,bins=20):
    if trades is None or not len(trades):return dict(available=False,reason='No authenticated trade tape; OHLCV cannot supply actual CVD')
    d=pd.DataFrame(trades).copy()
    if not {'timestamp','price','quantity','source','aggressor'}<=set(d):raise ValueError('Sourced timestamped trade fields required')
    if any(pd.Timestamp(t).tzinfo is None for t in d.timestamp):raise ValueError('Timezone-aware trade timestamps required')
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True);now=pd.Timestamp(now)
    if now.tzinfo is None:raise ValueError('Timezone-aware evaluation time required')
    if (d.timestamp>now).any():raise ValueError('Future trades cannot enter flow analytics')
    if (now-d.timestamp.max()).total_seconds()>maximum_age_seconds:return dict(available=False,reason='Stale trade tape')
    if d.source.isna().any() or d.source.eq('').any() or not np.isfinite(d[['price','quantity']].to_numpy(float)).all() or (d[['price','quantity']]<=0).any().any():raise ValueError('Positive sourced trade prices and quantities required')
    if not d.aggressor.isin(['BUY','SELL','UNKNOWN']).all():raise ValueError('Aggressor side must be observed or UNKNOWN')
    d=d.sort_values('timestamp');volume=float(d.quantity.sum());known=d.aggressor.ne('UNKNOWN');signed=np.where(d.aggressor.eq('BUY'),d.quantity,np.where(d.aggressor.eq('SELL'),-d.quantity,0))
    hist,edges=np.histogram(d.price,bins=max(1,min(100,int(bins))),weights=d.quantity)
    result=dict(available=True,timestamp=d.timestamp.max().isoformat(),sources=sorted(d.source.unique()),vwap=float(np.dot(d.price,d.quantity)/volume),vwap_deviation_pct=float(100*(d.price.iloc[-1]/(np.dot(d.price,d.quantity)/volume)-1)),volume=volume,aggressor_volume_coverage=float(d.loc[known,'quantity'].sum()/volume),volume_profile=[dict(low=float(a),high=float(b),volume=float(v)) for a,b,v in zip(edges[:-1],edges[1:],hist)])
    # Partial/unknown aggressor information cannot be presented as actual CVD.
    result.update(cumulative_volume_delta=float(signed.sum()) if known.all() else None,trade_imbalance=float(signed.sum()/volume) if known.all() else None,absorption='Unavailable: requires a synchronized depth-and-tape impact study',note='Trade-level VWAP/profile. No inference of institutional identity.')
    return result


def option_changes(previous,current):
    keys=('instrument','expiry','strike','option_type','source')
    if not previous or not current:return dict(available=False,reason='Two actual options snapshots required')
    if any(previous.get(k)!=current.get(k) or current.get(k) is None for k in keys):raise ValueError('Compare the same sourced option contract')
    if pd.Timestamp(previous['timestamp']).tzinfo is None or pd.Timestamp(current['timestamp']).tzinfo is None or pd.Timestamp(current['timestamp'])<=pd.Timestamp(previous['timestamp']):raise ValueError('Ordered timezone-aware option snapshots required')
    values=np.asarray([previous['oi'],current['oi'],previous['iv'],current['iv']],float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Observed nonnegative OI and IV required')
    return dict(available=True,oi_change=float(values[1]-values[0]),iv_change=float(values[3]-values[2]),iv_units='Same units as supplied snapshots',note='Observed changes; OI alone does not reveal buyer direction or institutional identity')
