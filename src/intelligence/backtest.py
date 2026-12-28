"""Long-only, capital-constrained daily research with actual close marks."""
import numpy as np
import pandas as pd
from src.intelligence.costs import CostPolicy,labelled_costs
from src.intelligence.statistics import return_metrics


def simulate(events,marks,score='expected_net',gate=None,capital=100000.,risk_pct=1.,maximum_positions=5):
    """Close signals enter next open. Missing marks abort, never carry silently.

    Future outcomes go only to execution, never selection or position sizing.
    Max five positions, 20% allocation, 1% risk, 0.1% ADV, no leverage.
    """
    if events.empty:return dict(metrics=dict(available=False,reason='No eligible events'),daily=[],trades=[])
    e=events.copy();dates=pd.DatetimeIndex(sorted(marks.origin_time.unique()));start=pd.Timestamp(e.origin_time.min())
    last=pd.Timestamp(e.event_end.max());dates=dates[(dates>=start)&(dates<=last)]
    prices=marks.drop_duplicates(['origin_time','instrument']).pivot(index='origin_time',columns='instrument',values='close')
    next_dates={}
    for ident,g in marks.groupby('instrument',sort=False):
        ts=pd.DatetimeIndex(sorted(g.origin_time.unique()));next_dates[ident]={a:b for a,b in zip(ts[:-1],ts[1:])}
    e['execute_date']=[next_dates.get(i,{}).get(pd.Timestamp(t),pd.NaT) for i,t in zip(e.instrument,e.origin_time)]
    allowed=np.ones(len(e),bool) if gate is None else np.asarray(gate(e),bool)
    candidates={k:g.sort_values(score,ascending=False) for k,g in e[allowed&e.execute_date.notna()].groupby('execute_date',sort=False)}
    cash=float(capital);active={};trades=[];daily=[];previous=float(capital)
    for day in dates:
        held_equity=cash+sum(p['quantity']*p['last_mark'] for p in active.values())
        for _,row in candidates.get(day,e.iloc[:0]).iterrows():
            ident=row.instrument
            if ident in active or len(active)>=maximum_positions:continue
            entry=float(row.entry_price);stop=float(row.stop_price);adv=float(row.average_volume)
            if not np.isfinite([entry,stop,adv]).all() or min(entry,adv)<=0:continue
            qty=int(np.floor(min(held_equity*.2/entry,held_equity*risk_pct/100/max(entry-stop,.01),cash/(entry*1.02),adv*.001)))
            if qty<1:continue
            fees=labelled_costs(pd.DataFrame([row]),[adv],quantity=[qty]).iloc[0]
            fee=float(fees.estimated_charges)
            if not np.isfinite(fee):raise ValueError('Missing execution charges')
            active[ident]=dict(quantity=qty,entry_price=entry,exit_price=float(row.exit_price),end=row.event_end,charges=fee,last_mark=entry,origin=str(row.origin_time),outcome=row.outcome)
            cash-=qty*entry
        for ident,p in list(active.items()):
            if p['end']<=day:
                cash+=p['quantity']*p['exit_price']-p['charges'];net=p['quantity']*(p['exit_price']-p['entry_price'])-p['charges']
                trades.append(dict(instrument=ident,origin=p['origin'],exit=str(day),quantity=p['quantity'],gross_pnl=net+p['charges'],charges=p['charges'],net_pnl=net,net_return_pct=100*net/(p['quantity']*p['entry_price']),outcome=p['outcome']));del active[ident]
            else:
                price=prices.at[day,ident] if day in prices.index and ident in prices else np.nan
                if not np.isfinite(price):raise ValueError(f'Missing portfolio mark for {ident} on {day}')
                p['last_mark']=float(price)
        equity=cash+sum(p['quantity']*p['last_mark'] for p in active.values())
        daily.append(dict(date=str(day),equity=equity,return_pct=100*(equity/previous-1),positions=len(active),cash=cash));previous=equity
    if active:raise ValueError('Missing closing tail; refusing incomplete portfolio results')
    metrics=return_metrics([r['return_pct'] for r in daily],[r['net_return_pct'] for r in trades])
    wins=sum(r['net_pnl'] for r in trades if r['net_pnl']>0);loss=-sum(r['net_pnl'] for r in trades if r['net_pnl']<0)
    metrics['profit_factor']=wins/loss if loss else None
    metrics['profit_factor_basis']='INR cash P&L, corrected in Phase 4'
    return dict(metrics=metrics,daily=daily,trades=trades,
                assumptions='Legacy v3 barrier/cost reproduction with corrected INR profit factor. New selective research uses v4 same-session fees and fee-reserved sizing. Historical membership unverified; research only.')
