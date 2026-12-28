"""Executable outcomes separate from origin-only inputs; missing is never a loss/win."""
import numpy as np
import pandas as pd
from src.intelligence.labels import triple_barriers,BarrierSpec,close_times
from src.intelligence.selective.costs import CashPolicy,fee_arrays,quantity_arrays

HORIZONS=(1,3,5,10,20,60)


def session_paths(times,market_times,horizon):
    positions=pd.Series(pd.DatetimeIndex(times)).map({t:i for i,t in enumerate(market_times)}).to_numpy(float);known=np.isfinite(positions);steps=np.r_[False,(np.diff(positions)!=1)|~known[1:]|~known[:-1]];cumulative=np.cumsum(steps);n=len(positions);end=np.arange(n)+horizon;complete=(end<n)&known
    safe=np.minimum(end,n-1);complete&=known[safe]&(cumulative[safe]==cumulative)
    past=np.arange(n)-20;complete_past=(past>=0)&known;complete_past&=known[np.maximum(past,0)]&(cumulative[np.maximum(past,0)]==cumulative)
    return complete,complete_past,positions


def daily_outcomes(frame,market_times,horizon,policy=CashPolicy()):
    if horizon not in HORIZONS:raise ValueError('Unreviewed holding period')
    frame=frame.reset_index(drop=True);h=horizon;n=len(frame);times=pd.DatetimeIndex(close_times(frame,'1d')).tz_convert('UTC');complete,past,positions=session_paths(times,market_times,h)
    sigma=frame.close.pct_change().rolling(20).std().to_numpy();adv=frame.volume.shift(1).rolling(20).mean().to_numpy();entry=frame.open.shift(-1).to_numpy();future=frame.close.shift(-h).to_numpy();width=np.maximum(.002,sigma*np.sqrt(h));stop=entry*(1-width)
    next_market={a:b for a,b in zip(market_times[:-1],market_times[1:])}
    market_end={a:b for a,b in zip(market_times[:-h],market_times[h:])}
    next_time=pd.Series(times).map(next_market);end_time=pd.Series(times).map(market_end)
    # Trading decisions are pre-open after the prior complete daily session.
    # This also avoids claiming a 16:00 signal before an evening special close.
    entry_due=pd.to_datetime(next_time,utc=True).dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(hours=9,minutes=15);decision=entry_due-pd.Timedelta(minutes=15)
    planned=pd.to_datetime(end_time,utc=True);label_end=planned.dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(days=1,hours=8)
    qty=quantity_arrays(entry,stop,sigma,adv,entry_due,planned,policy);gap=np.abs(entry/frame.close.to_numpy()-1)>1.5*np.maximum(sigma,.002)
    available=complete&np.isfinite(sigma)&np.isfinite(entry)&np.isfinite(future);executable=available&~gap&(qty>=1)
    exit_price=future.copy();exit_index=np.arange(n)+h;outcome=np.full(n,'TIME_EXIT',object);pending=executable.copy()
    low=frame.low.to_numpy();opening=frame.open.to_numpy()
    for offset in range(1,h+1):
        active=np.flatnonzero(pending);j=active+offset;hit=low[j]<=stop[active];chosen=active[hit]
        if len(chosen):exit_price[chosen]=np.minimum(opening[chosen+offset],stop[chosen]);exit_index[chosen]=chosen+offset;outcome[chosen]='STOP';pending[chosen]=False
    exit_at=pd.Series(pd.NaT,index=np.arange(n),dtype='datetime64[ns, UTC]');valid_end=available&(exit_index<n);exit_at.loc[valid_end]=times[exit_index[valid_end]]
    fees=fee_arrays(entry,exit_price,qty,entry_due,exit_at,sigma,adv,policy);gross=(exit_price/entry-1)*100;net=gross-100*fees.charges.to_numpy()/(entry*np.maximum(qty,1));charges=fees.charges.to_numpy()
    cancelled=available&gap;no_size=available&~gap&(qty<1);zero=cancelled|no_size;outcome[cancelled]='CANCELLED_GAP';outcome[no_size]='NO_SIZE';outcome[~available]='MISSING_OUTCOME'
    for a in (gross,net,charges):a[zero]=0.;a[~available]=np.nan
    events=triple_barriers(frame,BarrierSpec(horizon=h));target=events.target_before_stop.to_numpy();target[cancelled|no_size]=0.;target[~available]=np.nan
    barrier_fees=fee_arrays(events.entry_price,events.exit_price,qty,entry_due,events.event_end,sigma,adv,policy);barrier_net=events.gross_return_pct.to_numpy()-100*barrier_fees.charges.to_numpy()/(entry*np.maximum(qty,1));barrier_net[zero]=0.;barrier_net[~available]=np.nan
    # Direction labels retain cancelled gaps and failed executions. Conditional
    # trade outcomes are never used to cherry-pick the price-direction cohort.
    close_return=(future/frame.close.to_numpy()-1)*100;open_return=(future/entry-1)*100;close_return[~available]=np.nan;open_return[~available]=np.nan
    realized_vol=np.full(n,np.nan);r=frame.close.pct_change().to_numpy()
    sum_sq=np.r_[0.,np.cumsum(np.nan_to_num(r*r))];start=np.arange(n)+1;ends=np.minimum(np.arange(n)+h+1,n);rv=np.sqrt(np.maximum(0,(sum_sq[ends]-sum_sq[np.minimum(start,n)])/h));realized_vol[available]=rv[available]
    result=pd.DataFrame(dict(origin_time=times,decision_time=decision,entry_due=entry_due,label_end=label_end,planned_exit=planned,event_end=exit_at,entry_price=entry,stop_price=stop,take_price=entry*(1+2*width),exit_price=exit_price,volatility=sigma,average_volume=adv,quantity=qty,gross_return_pct=gross,net_return_pct=net,estimated_charges=charges,product=fees['product'],outcome=outcome,label_available=available,label_close_return=close_return,label_open_return=open_return,label_profit=np.where(available,(net>0).astype(float),np.nan),label_target=target,label_barrier_net=barrier_net,label_vol_expansion=np.where(available,(realized_vol>1.25*sigma).astype(float),np.nan),realized_vol=realized_vol,past_sessions_complete=past,horizon=h))
    return result
