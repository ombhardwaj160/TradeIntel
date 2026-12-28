"""Dated cash fees, realized settlement product and fee-aware whole-share sizing."""
from dataclasses import dataclass,asdict
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CashPolicy:
    capital: float=100000.
    risk_pct: float=1.
    allocation_pct: float=20.
    participation: float=.001
    intraday_broker_rate: float=.0003
    broker_cap: float=20.
    delivery_broker_per_order: float=0.
    dp_including_gst: float=15.93
    spread_bps: float=10.
    slippage_bps_per_side: float=5.
    impact_coefficient: float=.5
    broker_verified: bool=False

    def __post_init__(self):
        a=np.asarray([self.capital,self.risk_pct,self.allocation_pct,self.participation,self.intraday_broker_rate,self.broker_cap,self.delivery_broker_per_order,self.dp_including_gst,self.spread_bps,self.slippage_bps_per_side,self.impact_coefficient])
        if not np.isfinite(a).all() or (a<0).any() or self.capital<=0 or not 0<self.risk_pct<=2 or not 0<self.allocation_pct<=100 or not 0<self.participation<=.001:raise ValueError('Invalid conservative cash policy')
    def state(self):return asdict(self)


def _dates(values):
    if isinstance(values,pd.DatetimeIndex) and values.tz is not None:return values.tz_convert('Asia/Kolkata')
    if hasattr(values,'dtype') and isinstance(values.dtype,pd.DatetimeTZDtype):return pd.DatetimeIndex(values).tz_convert('Asia/Kolkata')
    if any(pd.notna(t) and pd.Timestamp(t).tzinfo is None for t in values):raise ValueError('Timezone-aware execution dates required')
    return pd.DatetimeIndex(pd.to_datetime(values,utc=True)).tz_convert('Asia/Kolkata')


def fee_arrays(entry,exit_price,quantity,entry_time,exit_time,sigma,average_volume,policy=CashPolicy(),force_product=None):
    if force_product not in (None,'intraday','delivery'):raise ValueError('Unknown cash product')
    buy,sell,q,vol,adv=np.broadcast_arrays(*[np.asarray(v,float) for v in (entry,exit_price,quantity,sigma,average_volume)]);n=len(buy)
    enter=_dates(entry_time);leave=_dates(exit_time)
    if len(enter)!=n or len(leave)!=n:raise ValueError('Execution/price arrays must align')
    intraday=np.asarray(enter.normalize()==leave.normalize()) if force_product is None else np.full(n,force_product=='intraday')
    if force_product=='intraday' and (enter.normalize()!=leave.normalize()).any():raise ValueError('Intraday cash positions cannot cross sessions')
    valid=np.isfinite(np.column_stack([buy,sell,q,vol,adv])).all(axis=1)&(buy>0)&(sell>0)&(q>=1)&(q==np.floor(q))&(vol>=0)&(adv>0)&np.asarray(leave>=enter)&~enter.isna()&~leave.isna()
    purchase=buy*q;sale=sell*q;turn=purchase+sale
    def exchange_rate(dates):
        # Before 2024 only a conservative standardised scenario is available,
        # not a verified broker-tier historical contract-note reconstruction.
        return np.where(dates>=pd.Timestamp('2024-10-01',tz='Asia/Kolkata'),.0000297,np.where(dates>=pd.Timestamp('2024-04-01',tz='Asia/Kolkata'),.0000322,.000035))
    brokerage=np.where(intraday,np.minimum(policy.broker_cap,purchase*policy.intraday_broker_rate)+np.minimum(policy.broker_cap,sale*policy.intraday_broker_rate),2*policy.delivery_broker_per_order)
    stt=np.where(intraday,sale*.00025,turn*.001);exchange=purchase*exchange_rate(enter)+sale*exchange_rate(leave);sebi=turn*.000001;stamp=purchase*np.where(intraday,.00003,.00015);gst=.18*(brokerage+exchange+sebi);dp=np.where(intraday,0.,policy.dp_including_gst)
    spread=turn*policy.spread_bps/20000;slippage=turn*policy.slippage_bps_per_side/10000
    with np.errstate(invalid='ignore',divide='ignore'):impact=turn*policy.impact_coefficient*vol*np.sqrt(q/adv)
    fields=dict(brokerage=brokerage,stt=stt,exchange=exchange,sebi=sebi,stamp=stamp,gst=gst,dp=dp,spread=spread,slippage=slippage,impact=impact)
    for key in fields:fields[key]=np.where(valid,fields[key],np.nan)
    fields['charges']=sum(fields.values());fields['available']=valid;fields['product']=np.where(intraday,'intraday','delivery');fields['historical_fee_verified']=False
    return pd.DataFrame(fields)


def quantity_arrays(entry,stop,sigma,average_volume,entry_time,planned_exit_time,policy=CashPolicy(),cash=None):
    entry,stop,vol,adv=np.broadcast_arrays(*[np.asarray(v,float) for v in (entry,stop,sigma,average_volume)]);distance=entry-stop;cash=np.broadcast_to(policy.capital if cash is None else cash,entry.shape)
    with np.errstate(invalid='ignore',divide='ignore'):
        upper=np.floor(np.minimum.reduce([np.full_like(entry,policy.capital*policy.allocation_pct/100)/entry,np.full_like(entry,policy.capital*policy.risk_pct/100)/distance,cash/entry,adv*policy.participation]))
    valid=np.isfinite(upper)&(upper>=1)&(entry>stop)&(stop>0)&np.isfinite(vol)&(vol>=0)&np.isfinite(adv)&(adv>0);upper=np.where(valid,upper,0.)
    planned=_dates(planned_exit_time);enter=_dates(entry_time)
    delivery=fee_arrays(entry,stop,upper,enter,planned,vol,adv,policy).charges.to_numpy()
    same=fee_arrays(entry,stop,upper,enter,enter,vol,adv,policy).charges.to_numpy();worst=np.fmax(delivery,same)
    with np.errstate(invalid='ignore',divide='ignore'):
        qty=np.floor(np.minimum.reduce([upper,(policy.capital*policy.risk_pct/100-worst)/distance,(policy.capital*policy.allocation_pct/100-worst)/entry,(cash-worst)/entry]))
    # Fees are monotone in q. Subtracting fees at the larger upper bound is
    # conservative and avoids sizing from the actual future exit/return.
    return np.where(valid&np.isfinite(qty),np.maximum(qty,0),0).astype(int)


def cash_fees(entry,exit_price,quantity,entry_time,exit_time,sigma,average_volume,policy=CashPolicy()):
    result=fee_arrays([entry],[exit_price],[quantity],[entry_time],[exit_time],[sigma],[average_volume],policy).iloc[0]
    if not result.available:raise ValueError('Observed positive prices/quantity, finite volatility, liquidity and ordered dates required')
    return result.to_dict()
