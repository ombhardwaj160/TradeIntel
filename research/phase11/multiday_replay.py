"""Research-only close exits layered on the existing shared cash and stop engine."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import os
import sys

from acquire_phase11 import APP, HERE

sys.path.insert(0,str(APP))
from src.intelligence.p8_portfolio import Bar, Replay
from phase11_panel import read, verify
from phase11_portfolio import ArchiveCalendar, context, order


class ScheduledCloseReplay(Replay):
    def __init__(self,capital,calendar,horizon):
        super().__init__(capital,calendar)
        if horizon<2:
            raise ValueError('Use the native same-day replay for H1')
        self.horizon=horizon
        self.slots={day:i for i,day in enumerate(calendar.dates)}

    def step(self,day,bars,orders=()):
        result=super().step(day,bars,orders)
        if self.unresolved:
            return result
        for ticker,pos in tuple(self.positions.items()):
            held=self.slots[day]-self.slots[pos['day']]+1
            if held>=self.horizon:
                # Native marks already reserve identical liquidation fees. The exit
                # transfers that value from marked inventory into unsettled cash.
                self._exit(ticker,bars[ticker].close,day,'Research scheduled delivery close')
        return self.snapshot()


def simulate(frame,quotes,calendar,h,capital,policy,start,stop):
    simulator=ScheduledCloseReplay(capital,calendar,h)
    lookup=dict(tuple(frame.groupby('slot',sort=True)))
    identities={}
    buys={}
    gross=0.
    proposed=0
    inventory_fraction=[]
    stride=h if policy=='top3_nonoverlap' else 5
    for slot in range(start,stop+h-1):
        origin=calendar.dates[slot]
        target=calendar.dates[slot+1]
        current=lookup.get(slot)
        orders=[]
        bars={}
        if slot<stop and policy!='no_trade' and slot%stride==0 and current is not None:
            ranks=context(current,'v2_ranker',3)
            for row in ranks.itertuples(index=False):
                proposed+=1
                instruction=replace(order(row,origin),overnight=True)
                orders.append(instruction)
                if instruction.instrument not in simulator.positions:
                    identities[instruction.instrument]=(row.isin,row.symbol)
        for ticker in {item.instrument for item in orders}|simulator.positions.keys():
            isin,symbol=identities[ticker]
            data=quotes.get((str(target),isin,symbol))
            if data is None:
                continue
            previous,o,hi,lo,c,v=data
            liquid=o>0 and v>=2*capital*.2/o
            bars[ticker]=Bar(previous,o,hi,lo,c,v,liquid,True,True)
        offset=len(simulator.log)
        simulator.step(target,bars,orders)
        if simulator.unresolved:
            break
        for fill in simulator.log[offset:]:
            name=fill['instrument']
            if fill['status']=='BUY':
                buys[name]=fill['q']*fill['price']
            elif fill['status']=='EXIT':
                gross+=fill['q']*fill['price']-buys.pop(name)
        inventory_fraction.append(sum(p['q']*p['mark'] for p in simulator.positions.values())/capital)
    result=simulator.snapshot()
    stats=Counter(item['status'] for item in result['log'])
    net=[item['net_pnl_inr'] for item in result['log'] if item['status']=='EXIT']
    losses=-sum(value for value in net if value<0)
    return dict(horizon=h,capital_inr=capital,policy=policy,orders=proposed,executed=stats['BUY'],
                exits=stats['EXIT'],rejected_or_withheld=proposed-stats['BUY'],
                unpriced_or_open=result['open_positions'],unresolved=bool(result['unresolved']),
                gross_pnl_inr=gross,charges_inr=result['charges_inr'],realised_net_pnl_inr=result['realised_pnl_inr'],
                net_return=result['equity_inr']/capital-1 if result['equity_inr'] is not None else None,
                max_drawdown=result['max_drawdown'],turnover_multiple=result['turnover_inr']/capital,
                win_rate=sum(val>0 for val in net)/len(net) if net else None,
                profit_factor=sum(val for val in net if val>0)/losses if losses else None,
                cash_utilization=sum(inventory_fraction)/len(inventory_fraction) if inventory_fraction else None,
                actual_trades=0)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.parse_args()
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)
    import pandas as pd

    spec=read(HERE/'MULTI_DAY_REPLAY_SPEC.json')
    working=read(HERE/'PHASE11_PANEL_RECEIPT.json')
    archive=read(HERE/'PHASE11_ARCHIVE_RECEIPT.json')
    calendar=ArchiveCalendar(read(HERE/'NSE_ARCHIVE_SLATE.json')['regular'])
    start,stop=spec['origins']
    scores=pd.read_parquet(verify(working['path'],working['sha256']),filters=[('slot','>=',start),('slot','<',stop)])
    history=pd.read_parquet(verify(archive['path'],archive['sha256']),filters=[('day','<=',str(calendar.dates[stop+max(spec['held_sessions'])-1]))],
                            columns=['day','isin','symbol','official_previous_close','open','high','low','close','volume'])
    duplicate=history.duplicated(['day','isin'],keep=False)
    quotes={tuple(row[:3]):tuple(row[3:]) for row in history.loc[~duplicate].itertuples(index=False,name=None)}
    portfolio=[simulate(scores,quotes,calendar,h,capital,policy,start,stop)
               for h in spec['held_sessions'] for capital in spec['capital_inr'] for policy in spec['policies']]
    pd.DataFrame(portfolio).to_csv(HERE/'MULTI_DAY_PORTFOLIO_RESULTS.csv',index=False)
    print({'policies':len(portfolio),'memory_guard':job.status()},flush=True)


if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[name]='2'
    main()
