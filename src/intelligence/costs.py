"""Declared Indian research fee/spread scenarios, never fabricated quotes."""
from dataclasses import dataclass,asdict
from datetime import date
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostPolicy:
    capital: float=100000.
    risk_pct: float=1.
    maximum_allocation_pct: float=20.
    brokerage_cap: float=20.
    delivery_brokerage: float=0.
    dp_charge: float=15.93
    assumed_spread_bps: float=10.
    slippage_per_side_bps: float=5.
    impact_coefficient: float=.5
    maximum_participation: float=.001
    broker_verified: bool=False

    def __post_init__(self):
        if self.capital<=0 or not 0<self.risk_pct<=2 or not 0<self.maximum_allocation_pct<=100 or min(self.brokerage_cap,self.delivery_brokerage,self.dp_charge,self.assumed_spread_bps,self.slippage_per_side_bps)<0:raise ValueError('Invalid conservative cost/risk policy')

    def to_dict(self):return asdict(self)


def labelled_costs(events,average_volume,policy=CostPolicy(),product='delivery',quantity=None):
    """Vectorised costs under explicit assumptions; historical uncertainty kept."""
    d=events.copy();entry=d.entry_price.to_numpy(float);exit=d.exit_price.to_numpy(float)
    distance=np.abs(entry-d.stop_price.to_numpy(float))
    qty=np.floor(np.minimum(policy.capital*policy.maximum_allocation_pct/100/entry,policy.capital*policy.risk_pct/100/np.maximum(distance,.01)))
    if quantity is not None:
        qty=np.broadcast_to(np.asarray(quantity,float),entry.shape)
        if not np.isfinite(qty).all() or (qty<1).any() or (qty!=np.floor(qty)).any():raise ValueError('Execution quantity must be a positive integer')
    volume=np.asarray(average_volume,float)
    participation=np.divide(qty,volume,out=np.full_like(qty,np.nan),where=volume>0)
    buy=entry*qty;sell=exit*qty;turn=buy+sell
    dates=pd.to_datetime(d.origin_time,utc=True).dt.tz_convert('Asia/Kolkata')
    # Official maximum cash tiers for reviewed periods. Earlier fees are a
    # standardised conservative scenario, not claimed historical contract notes.
    exch=np.where(dates>=pd.Timestamp('2024-10-01',tz='Asia/Kolkata'),.0000297,np.where(dates>=pd.Timestamp('2024-04-01',tz='Asia/Kolkata'),.0000322,.000035))
    broker=np.full(len(d),policy.delivery_brokerage*2) if product=='delivery' else np.minimum(policy.brokerage_cap,.0003*buy)+np.minimum(policy.brokerage_cap,.0003*sell)
    stt=turn*.001 if product=='delivery' else sell*.00025
    exchange=turn*exch;sebi=turn*.000001;stamp=buy*(.00015 if product=='delivery' else .00003)
    gst=.18*(broker+exchange+sebi)
    spread=turn*policy.assumed_spread_bps/20000
    slippage=turn*policy.slippage_per_side_bps/10000
    impact=turn*policy.impact_coefficient*np.nan_to_num(d.volatility.to_numpy(float))*np.sqrt(np.maximum(participation,0))
    dp=np.full(len(d),policy.dp_charge if product=='delivery' else 0.)
    total=broker+stt+exchange+sebi+stamp+gst+spread+slippage+impact+dp
    cost_pct=np.divide(100*total,buy,out=np.full_like(buy,np.nan),where=buy>0)
    valid=(qty>=1)&np.isfinite(total)&(participation<=policy.maximum_participation)&np.isfinite(d.gross_return_pct)
    return pd.DataFrame(dict(quantity=qty,estimated_charges=total,cost_pct=cost_pct,
                             net_return_pct=np.where(valid,d.gross_return_pct-cost_pct,np.nan),
                             meta_profitable=np.where(valid,(d.gross_return_pct-cost_pct>0).astype(float),np.nan),
                             participation=participation,liquidity_ok=valid,
                             fee_schedule_verified=(dates>=pd.Timestamp('2024-10-01',tz='Asia/Kolkata'))&policy.broker_verified,
                             cost_assumptions='Configured brokerage/DP and assumed spread/slippage/impact; not observed bid-ask'),index=d.index)
