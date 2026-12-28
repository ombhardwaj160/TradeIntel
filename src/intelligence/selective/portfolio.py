"""Version 4 cash accounting: fee-aware risk, cash PF and independently reconciled curves."""
from dataclasses import replace
import numpy as np
import pandas as pd
from src.intelligence.selective.costs import CashPolicy,quantity_arrays,cash_fees
from src.intelligence.statistics import block_bootstrap_ci


def portfolio_metrics(daily,trades,capital,block=20):
    if not daily:return dict(available=False,reason='No observed daily equity marks')
    equity=np.asarray([d['equity'] for d in daily],float);gross=np.asarray([d['gross_equity'] for d in daily],float);returns=np.asarray([d['return_pct'] for d in daily],float);pnl=np.asarray([t['net_pnl'] for t in trades],float);wins=pnl[pnl>0].sum();loss=-pnl[pnl<0].sum();peak=np.maximum.accumulate(np.r_[capital,equity])[1:];down=np.minimum(returns,0);deviation=returns.std(ddof=1) if len(returns)>1 else 0.
    return dict(available=True,net_return_pct=float(100*(equity[-1]/capital-1)),gross_return_pct=float(100*(gross[-1]/capital-1)),gross_pnl_inr=float(sum(t['gross_pnl'] for t in trades)),charges_inr=float(sum(t['charges'] for t in trades)),net_pnl_inr=float(pnl.sum()),trades=len(trades),win_rate=float((pnl>0).mean()) if len(pnl) else None,profit_factor=float(wins/loss) if loss>0 else None,net_expectancy_inr=float(pnl.mean()) if len(pnl) else None,maximum_drawdown_pct=float(100*(equity/peak-1).min()),annualised_sharpe=float(np.sqrt(252)*returns.mean()/deviation) if len(pnl) and deviation>0 else None,annualised_sortino=float(np.sqrt(252)*returns.mean()/np.sqrt(np.mean(down**2))) if len(pnl) and (down<0).any() else None,confidence_interval=block_bootstrap_ci(returns,block=block) if len(pnl) else dict(available=False,reason='No executed trades'),accounting_error_inr=float((equity[-1]-capital)-pnl.sum()),cash_dividends_included=False,costs_are_scenario=True)


def simulate(events,marks,score='expected_net',gate=None,capital=100000.,risk_pct=1.,maximum_positions=5,policy=None):
    policy=policy or CashPolicy(capital=capital,risk_pct=risk_pct);capital=policy.capital
    if maximum_positions<1:raise ValueError('Positive maximum positions required')
    if events.empty:return dict(metrics=dict(available=False,reason='No forecast cohort'),daily=[],trades=[])
    e=events.copy();m=marks.copy();e['origin_time']=pd.to_datetime(e.origin_time,utc=True);m['origin_time']=pd.to_datetime(m.origin_time,utc=True)
    if m.duplicated(['origin_time','instrument']).any():raise ValueError('Duplicate portfolio marks')
    allowed=np.ones(len(e),bool) if gate is None else np.asarray(gate(e))
    if len(allowed)!=len(e) or not pd.Series(allowed).isin([True,False]).all():raise ValueError('Explicit boolean forecast gate required')
    selected=e.loc[allowed.astype(bool)].copy()
    if 'label_available' in selected and not selected.label_available.all():return dict(metrics=dict(available=False,reason='Selected forecasts have unobserved/incomplete outcomes',missing_selected=int((~selected.label_available).sum())),daily=[],trades=[])
    times=pd.DatetimeIndex(sorted(m.origin_time.unique()));first=e.origin_time.min();tail=pd.to_datetime(e.event_end,utc=True).max()
    if pd.isna(tail):tail=e.origin_time.max()
    times=times[(times>=first)&(times<=tail)];m=m[(m.origin_time>=first)&(m.origin_time<=tail)];prices=m.pivot(index='origin_time',columns='instrument',values='close')
    if 'entry_due' not in e:
        lookup={}
        for ident,g in m.groupby('instrument',observed=True,sort=False):
            ts=sorted(g.origin_time.unique());lookup.update({(str(ident),pd.Timestamp(a)):pd.Timestamp(b).tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(hours=9,minutes=15) for a,b in zip(ts[:-1],ts[1:])})
        e['entry_due']=[lookup.get((str(i),t),pd.NaT) for i,t in zip(e.instrument,e.origin_time)];selected=e.loc[allowed.astype(bool)].copy()
    selected['execute_date']=pd.to_datetime(selected.entry_due,utc=True).dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(hours=16);selected['execute_date']=selected.execute_date.dt.tz_convert('UTC')
    if len(selected) and (selected[score].isna().any() or selected.execute_date.isna().any()):return dict(metrics=dict(available=False,reason='Selected forecast has no finite score or observed execution session'),daily=[],trades=[])
    candidates={d:g.sort_values([score,'instrument'],ascending=[False,True],kind='stable') for d,g in selected.groupby('execute_date',observed=True,sort=False)}
    cash=float(capital);gross_cash=float(capital);active={};trades=[];daily=[];fees_paid=0.;previous=capital;cancelled=0;rejected_size=0
    for day in times:
        equity=cash+sum(p['quantity']*p['last_mark'] for p in active.values());reserved=sum(p['reserve'] for p in active.values())
        for _,row in candidates.get(day,e.iloc[:0]).iterrows():
            if len(active)>=maximum_positions:break
            ident=str(row.instrument)
            if ident in active:continue
            if row.outcome in ('CANCELLED_GAP','NO_SIZE'):cancelled+=1;continue
            entry=float(row.entry_price);stop=float(row.stop_price);sigma=float(row.volatility);adv=float(row.average_volume)
            if not np.isfinite([entry,stop,sigma,adv]).all() or not 0<stop<entry or adv<=0:raise ValueError('Missing valid execution/risk inputs')
            due=pd.Timestamp(row.entry_due);planned=pd.Timestamp(row.get('planned_exit',due+pd.Timedelta(days=30)))
            if pd.isna(planned):return dict(metrics=dict(available=False,reason='Planned horizon unavailable'),daily=[],trades=[])
            size_policy=replace(policy,capital=max(equity,.01));qty=int(quantity_arrays([entry],[stop],[sigma],[adv],[due],[planned],size_policy,cash=[max(0,cash-reserved)])[0])
            if qty<1:rejected_size+=1;continue
            reserve=max(cash_fees(entry,stop,qty,due,planned,sigma,adv,policy)['charges'],cash_fees(entry,stop,qty,due,due,sigma,adv,policy)['charges'])
            if qty*entry+reserve>cash-reserved+1e-8:raise ValueError('Cash/fee reserve invariant violated')
            active[ident]=dict(quantity=qty,entry_price=entry,exit_price=float(row.exit_price),end=pd.Timestamp(row.event_end),last_mark=entry,origin=str(row.origin_time),entry_due=due,outcome=str(row.outcome),sigma=sigma,adv=adv,reserve=reserve)
            cash-=qty*entry;gross_cash-=qty*entry;reserved+=reserve
        for ident,p in list(active.items()):
            if p['end']<=day:
                fee=cash_fees(p['entry_price'],p['exit_price'],p['quantity'],p['entry_due'],p['end'],p['sigma'],p['adv'],policy);cost=float(fee['charges']);gross_pnl=p['quantity']*(p['exit_price']-p['entry_price']);net=gross_pnl-cost;cash+=p['quantity']*p['exit_price']-cost;gross_cash+=p['quantity']*p['exit_price'];fees_paid+=cost
                trades.append(dict(instrument=ident,origin=p['origin'],entry=str(p['entry_due']),exit=str(day),quantity=p['quantity'],entry_price=p['entry_price'],exit_price=p['exit_price'],gross_pnl=gross_pnl,charges=cost,net_pnl=net,net_return_pct=100*net/(p['quantity']*p['entry_price']),product=fee['product'],outcome=p['outcome']));del active[ident]
            else:
                mark=prices.at[day,ident] if day in prices.index and ident in prices else np.nan
                if not np.isfinite(mark):return dict(metrics=dict(available=False,reason=f'Missing portfolio mark for {ident} on {day}'),daily=daily,trades=trades)
                p['last_mark']=float(mark)
        held=sum(p['quantity']*p['last_mark'] for p in active.values());equity=cash+held;gross_equity=gross_cash+held
        if abs(gross_equity-equity-fees_paid)>1e-5 or cash<-.000001:raise ValueError('Gross/net/fees or no-borrowing accounting invariant failed')
        daily.append(dict(date=str(day),equity=equity,gross_equity=gross_equity,cumulative_charges=fees_paid,return_pct=100*(equity/previous-1),cash=cash,positions=len(active)));previous=equity
    if active:return dict(metrics=dict(available=False,reason='Missing closing tail'),daily=daily,trades=trades)
    h=int(e.horizon.max()) if 'horizon' in e else 20;metrics=portfolio_metrics(daily,trades,capital,block=max(20,h));metrics.update(selected_forecasts=len(selected),cancelled_or_no_size=cancelled,rejected_position_size=rejected_size,decision_coverage=float(allowed.astype(bool).mean()))
    if abs(metrics.get('accounting_error_inr',0))>1e-5:raise ValueError('Final cash and trade ledger do not reconcile')
    return dict(metrics=metrics,daily=daily,trades=trades,version=4,assumptions='Next observed open; same-session intraday vs later delivery charges; stop risk and cash include fee reserves. Missing marks abort. Scenario spreads/fees, unverified historical membership/actions and omitted cash dividends prevent live qualification.')
