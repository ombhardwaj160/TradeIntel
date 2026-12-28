"""Isolated application of the existing shared-cash replay to official daily bars."""
from collections import Counter
from datetime import date, datetime, time
import math

import numpy as np
import pandas as pd

from src.intelligence.daily.calendar import IST
from src.intelligence.p7_reward import _cost
from src.intelligence.p8_portfolio import Bar, Order, Replay
from phase11_panel import DESIGN, HERE, read, write_json

CAPITALS=(500,1000,5000,10000,100000)


class ArchiveCalendar:
    def __init__(self, sessions):
        self.dates=[date.fromisoformat(d) for d in sessions]
        self.follow=dict(zip(self.dates,self.dates[1:]))

    def session(self, day):
        return day in self.dates

    def following(self, day):
        return self.follow.get(day)


def stop_price(close,sigma):
    return close*(1-min(.20,max(.01,sigma)))


def order(row, day):
    return Order('NSE:'+row.isin,'unknown_sector','unknown_risk_group',
                 datetime.combine(day,time(18),IST),row.origin_close,
                 stop_price(row.origin_close,-row.negative_volatility20),row.adv20,-row.negative_volatility20)


def context(g, name, k):
    return g.sort_values(name,ascending=False,kind='stable').head(k)


def sizing(row,scaler,origin,delivery):
    spot=row.origin_close
    report=order(row,origin)
    q=scaler._size(spot,report,.2*scaler.initial,.01*scaler.initial)
    if q==0:
        return None
    cost=(_cost(spot*q,'buy',delivery,q,report.adv,report.sigma)+
          _cost(spot*q,'sell',delivery,q,report.adv,report.sigma))/(q*spot)
    return q,cost


def opportunity(frame):
    top=frame[frame.v2_order.le(20)]
    critic=top[top.critic_pass]
    names=['ranker','critic_only','two_stage','lowvol_liquidity','mean_reversion','momentum','random','no_trade']
    records=[]
    screens={}
    horizons=read(DESIGN)['horizons']
    for h in horizons:
        target=f'actual_{h}'
        for capital in CAPITALS:
            today=[]
            replay=Replay(capital,None)
            for _,g in frame.groupby('slot',sort=True):
                selected={'ranker':g[g.v2_order.le(20)],'critic_only':g[g.v2_order.le(20)&g.critic_pass],
                          'lowvol_liquidity':context(g,'signal_low_vol_liquidity',20),
                          'mean_reversion':context(g,'signal_mean_reversion',20),'momentum':context(g,'signal_momentum5',20),
                          'random':context(g,'signal_random_seed_10',20),'no_trade':g.iloc[:0]}
                for name,piece in selected.items():
                    eligible=[]
                    fees=[]
                    day=date.fromisoformat(g.session.iloc[0])
                    for row in piece.itertuples():
                        sized=sizing(row,replay,day,h>1)
                        if sized is not None:
                            eligible.append(row.Index)
                            fees.append(sized[1])
                    valid=piece.loc[eligible].assign(hurdle=fees)
                    variants={name:valid}
                    if name=='critic_only':
                        # Only a one-session fitted point estimate is available. Reusing it
                        # as a multi-session expected return would change its target.
                        conditional=(valid.v2_logistic_control.ge(.55)&valid.v2_ridge.gt(valid.hurdle))
                        trade=valid[conditional] if h==1 else valid.iloc[:0]
                        variants['two_stage']=trade
                        if h==1:
                            screens[(capital,int(g.slot.iloc[0]))]=trade.sort_values(
                                'v2_ranker',ascending=False,kind='stable').head(3)['isin'].tolist()
                    for name2,current in variants.items():
                        actual=current[target].dropna()
                        today.append(dict(policy=name2,proposed=len(piece) if name2!='two_stage' else len(valid),
                                          affordable=len(current),labelled=len(actual),hurdle=current.hurdle.median() if len(current) else np.nan,
                                          top_gross=actual.mean(),cleared_hurdle=actual.gt(current.loc[actual.index,'hurdle']).mean() if len(actual) else np.nan))
            data=pd.DataFrame(today)
            for name in names:
                g=data[data.policy.eq(name)]
                records.append(dict(horizon=h,capital_inr=capital,policy=name,
                                    dates=len(g),proposed_slots=g.proposed.sum(),affordable_slots=g.affordable.sum(),
                                    labelled_slots=g.labelled.sum(),median_date_fee_hurdle=g.hurdle.dropna().median() if g.hurdle.notna().any() else np.nan,
                                    mean_date_gross_return=g.top_gross.mean(),fraction_exceeding_planning_hurdle=g.cleared_hurdle.mean(),
                                    paired_profitability_supported=False,
                                    support='H1 point and probability available' if h==1 else 'Horizon point and probability unavailable'))
    pd.DataFrame(records).to_csv(HERE/'COST_AWARE_OPPORTUNITY_RESULTS.csv',index=False)
    v=frame.origin_close.to_numpy()
    sigma=-frame.negative_volatility20.to_numpy()
    adv=frame.adv20.to_numpy()
    stops=stop_price_vector(v,sigma)
    # One share is the necessary and sufficient minimum under monotonically increasing risk and debit.
    fee_fn=np.vectorize(_cost,otypes=[float],excluded={1,2,3})
    buy=fee_fn(v,'buy',True,1,adv,sigma)
    sell=fee_fn(stops,'sell',True,1,adv,sigma)
    affordable=(v+buy<=200)&(v-stops+buy+sell<=10)&(adv>=1000)
    diagnostics=dict(top20_slots=len(top),critic_retained=len(critic),critic_labelled=int(critic.actual_1.notna().sum()),
                     top20_mean_gross=top.groupby('slot').actual_1.mean().mean(),
                     critic_mean_gross=critic.groupby('slot').actual_1.mean().mean(),
                     overlapping_dates=int(critic.slot.nunique()),
                     rejection_counts={name[7:]:int(top[name].sum()) for name in top.columns if name.startswith('reject_')},
                     affordable_1000_all_universe=int(affordable.sum()),denominator_1000=len(frame),
                     affordable_1000_fraction=float(affordable.mean()),
                     all_account_proposals_no_trade_only=not any(screens.values()))
    write_json(HERE/'OPPORTUNITY_DIAGNOSTICS.json',diagnostics)
    return screens,diagnostics


def stop_price_vector(price,sigma):
    return price*(1-np.clip(sigma,.01,.20))


def portfolio(frame,screens):
    slate=read(HERE/'NSE_ARCHIVE_SLATE.json')['regular']
    begin,end=read(DESIGN)['zero_fit_origins']
    calendar=ArchiveCalendar(slate)
    groups=dict(tuple(frame.groupby('slot',sort=True)))
    all_records=[]
    for capital in CAPITALS:
        for name,k in [('top1',1),('top3',3),('top5',5),('top10',10),('weekly_top3',3),('two_stage',3),('no_trade',0)]:
            simulator=Replay(capital,calendar)
            bought=[]
            gross=[]
            posted=0
            dollar_days=0.
            for slot in range(begin,end):
                origin,entry=calendar.dates[slot:slot+2]
                g=groups.get(slot)
                bars={}
                orders=[]
                if g is not None and k>0:
                    if name=='two_stage':
                        chosen=g[g['isin'].isin(screens.get((capital,slot),[]))].sort_values('v2_ranker',ascending=False,kind='stable')
                    elif name=='weekly_top3' and slot%5:
                        chosen=g.iloc[:0]
                    else:
                        chosen=context(g,'v2_ranker',k)
                    for r in chosen.itertuples(index=False):
                        committed=order(r,origin)
                        orders.append(committed)
                        complete=bool(r.execution_basis and math.isfinite(r.entry_open) and r.entry_open>0)
                        conservative_liquidity=complete and r.entry_volume>=2*capital*.2/r.entry_open
                        # A short special evening window is outside the score slate;
                        # do not silently reuse the earlier regular close as its reference.
                        bars[committed.instrument]=Bar(r.entry_previous,r.entry_open,r.entry_high,r.entry_low,
                                                       r.entry_close,r.entry_volume,bool(conservative_liquidity),True,complete)
                stamp=len(simulator.log)
                posted+=len(orders)
                simulator.step(entry,bars,orders)
                fills=simulator.log[stamp:]
                debits={row['instrument']:row['price']*row['q'] for row in fills if row['status']=='BUY'}
                bought.extend(debits.values())
                dollar_days+=sum(debits.values())
                gross.extend(row['price']*row['q']-debits[row['instrument']] for row in fills if row['status']=='EXIT')
                if simulator.unresolved:
                    break
            terminal=simulator.snapshot()
            net=np.array([row['net_pnl_inr'] for row in simulator.log if row['status']=='EXIT'])
            losses=-net[net<0].sum()
            reason=Counter(row['reason'] for row in simulator.log if row['status']=='REJECTED')
            all_records.append(dict(capital_inr=capital,policy=name,horizon=1,orders=posted,executed=len(bought),
                                    rejected_or_withheld=posted-len(bought),rejected_risk=sum(v for k,v in reason.items() if 'risk' in k),
                                    unpriced_or_open=terminal['open_positions']+int(bool(terminal['unresolved'])),
                                    gross_pnl_inr=sum(gross),charges_inr=terminal['charges_inr'],
                                    net_pnl_inr=terminal['realised_pnl_inr'],net_return=terminal['equity_inr']/capital-1 if terminal['equity_inr'] is not None else None,
                                    max_drawdown=terminal['max_drawdown'],turnover_multiple=terminal['turnover_inr']/capital,
                                    win_rate=(net>0).mean() if len(net) else None,
                                    profit_factor=net[net>0].sum()/losses if losses>0 else None,
                                    cash_utilization=dollar_days/(capital*(end-begin)),actual_trades=0,
                                    scenario='official historical OHLC marks, no order receipt; current tariff plus slippage model'))
    result=pd.DataFrame(all_records)
    result.to_csv(HERE/'PORTFOLIO_RESEARCH_RESULTS.csv',index=False)
    return result
