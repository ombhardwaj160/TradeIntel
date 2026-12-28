"""Causal triple-barrier outcomes and overlap-aware sample weighting."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.intelligence.data import validate_candles


@dataclass(frozen=True)
class BarrierSpec:
    horizon: int=5
    profit_multiple: float=2.
    stop_multiple: float=1.
    volatility_window: int=20
    max_entry_gap_vol: float=1.5
    minimum_width: float=.002

    def __post_init__(self):
        if not 1<=self.horizon<=100 or min(self.profit_multiple,self.stop_multiple,self.minimum_width)<=0 or self.volatility_window<5:
            raise ValueError('Invalid frozen barrier parameters')


def close_times(frame,timeframe):
    stamps=pd.to_datetime(frame.timestamp,utc=True)
    if timeframe=='1d':return stamps.dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(hours=16)
    if timeframe=='5m':return stamps+pd.Timedelta(minutes=5)
    raise ValueError('Unsupported source timeframe')


def triple_barriers(frame,spec=BarrierSpec(),timeframe='1d',side=1):
    """Enter next open; barriers use only origin-time volatility.

    A candle touching both boundaries is a conservative stop outcome. Missing
    paths are never interpolated. Intraday events never cross overnight.
    Returns future outcomes separately; no label column belongs in features.
    """
    d,_=validate_candles(frame,timeframe)
    if side not in (-1,1):raise ValueError('Signal side must be +1 or -1')
    n=len(d);h=spec.horizon
    prices=d.close.to_numpy(float);opening=d.open.to_numpy(float);high=d.high.to_numpy(float);low=d.low.to_numpy(float)
    sigma=d.close.pct_change().rolling(spec.volatility_window,min_periods=spec.volatility_window).std().to_numpy()
    width=np.maximum(spec.minimum_width,sigma*np.sqrt(h))
    entry=np.r_[opening[1:],np.nan]
    take=entry*(1+side*spec.profit_multiple*width)
    stop=entry*(1-side*spec.stop_multiple*width)
    end=np.full(n,-1,int);exit_price=np.full(n,np.nan);outcome=np.full(n,'UNMATURED',dtype=object)
    target=np.full(n,np.nan);collision=np.zeros(n,bool)
    origins=np.arange(n)
    pending=np.isfinite(width)&np.isfinite(entry)&(origins+h<n)
    gap=np.abs(entry/prices-1)>spec.max_entry_gap_vol*np.maximum(sigma,spec.minimum_width)
    outcome[pending&gap]='CANCELLED_GAP';pending&=~gap
    if timeframe=='5m':
        session=pd.to_datetime(d.timestamp,utc=True).dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m-%d').to_numpy()
        last=np.minimum(n-1,origins+h)
        pending&=session==session[last]
        # Every intervening five-minute bar must be present.
        stamps=pd.to_datetime(d.timestamp,utc=True).astype('int64').to_numpy()
        complete=stamps[last]-stamps==h*300_000_000_000
        pending&=complete
    else:
        # Long unexplained gaps make the outcome unavailable, not a later close.
        gaps=np.r_[False,np.diff(pd.to_datetime(d.timestamp,utc=True).astype('int64').to_numpy())>10*86400_000_000_000]
        cumulative=np.cumsum(gaps)
        pending&=(cumulative[np.minimum(n-1,origins+h)]-cumulative)==0
    for offset in range(1,h+1):
        active=np.flatnonzero(pending&(origins+offset<n))
        if not len(active):break
        j=active+offset
        hit_stop=low[j]<=stop[active] if side==1 else high[j]>=stop[active]
        hit_target=high[j]>=take[active] if side==1 else low[j]<=take[active]
        stopped=active[hit_stop];won=active[hit_target&~hit_stop]
        if len(stopped):
            jj=stopped+offset
            fill=np.minimum(opening[jj],stop[stopped]) if side==1 else np.maximum(opening[jj],stop[stopped])
            exit_price[stopped]=fill;target[stopped]=0.;end[stopped]=jj;outcome[stopped]='STOP'
            collision[active[hit_target&hit_stop]]=True
        if len(won):exit_price[won]=take[won];target[won]=1.;end[won]=won+offset;outcome[won]='TARGET'
        pending[stopped]=False;pending[won]=False
    vertical=np.flatnonzero(pending&(origins+h<n))
    exit_price[vertical]=prices[vertical+h];target[vertical]=0.;end[vertical]=vertical+h;outcome[vertical]='TIMEOUT'
    gross=side*(exit_price/entry-1)*100
    times=pd.DatetimeIndex(close_times(d,timeframe)).tz_convert('UTC')
    ends=pd.Series(pd.NaT,index=np.arange(n),dtype='datetime64[ns, UTC]')
    known=end>=0
    ends.loc[known]=times[end[known]]
    result=pd.DataFrame(dict(origin_time=times,event_end=ends,entry_price=entry,take_price=take,stop_price=stop,
                             exit_price=exit_price,gross_return_pct=gross,target_before_stop=target,
                             outcome=outcome,collision=collision,volatility=sigma,barrier_width=width,
                             event_start_index=origins+1,event_end_index=end,side=side))
    return result


def sample_uniqueness(events):
    """Compute on the selected training events only, separately per stock."""
    weights=pd.Series(np.nan,index=events.index,dtype=float)
    for _,group in events.groupby('instrument',sort=False):
        valid=group[(group.event_end_index>=group.event_start_index)&group.event_end_index.notna()]
        if valid.empty:continue
        end=int(valid.event_end_index.max())+2
        changes=np.zeros(end+1)
        np.add.at(changes,valid.event_start_index.to_numpy(int),1)
        np.add.at(changes,valid.event_end_index.to_numpy(int)+1,-1)
        concurrent=np.cumsum(changes[:-1])
        inverse=np.divide(1.,concurrent,out=np.zeros_like(concurrent),where=concurrent>0)
        prefix=np.r_[0.,np.cumsum(inverse)]
        a=valid.event_start_index.to_numpy(int);b=valid.event_end_index.to_numpy(int)
        weights.loc[valid.index]=(prefix[b+1]-prefix[a])/(b-a+1)
    return weights.fillna(0.)
