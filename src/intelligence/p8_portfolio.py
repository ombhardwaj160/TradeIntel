"""Deterministic NSE cash replay with shared funds and per-order point-in-time evidence."""
from dataclasses import dataclass
from datetime import date,datetime,time
import math

from .daily.calendar import IST
from .p7_reward import _cost


@dataclass(frozen=True)
class Order:
    instrument: str
    sector: str
    risk_group: str
    observed_at: datetime
    previous_close: float
    stop: float
    adv: float
    sigma: float
    overnight: bool=False


@dataclass(frozen=True)
class Bar:
    previous_close: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    verified: bool
    regular_session: bool
    unchanged_basis: bool


class Replay:
    """Daily-bar fills, with settled cash only and stop-first intraday exits."""
    def __init__(self,capital,calendar):
        if not math.isfinite(capital) or capital<=0:
            raise ValueError('Positive finite research capital required')
        self.initial=self.cash=self.equity=self.peak=float(capital)
        self.calendar=calendar
        self.day=None
        self.positions={}
        self.settling=[]
        self.log=[]
        self.unresolved=None
        self.drawdown=0.
        self.total_cost=0.
        self.turnover=0.

    @staticmethod
    def _valid(bar):
        basic=(bar.previous_close,bar.open,bar.high,bar.low,bar.close,bar.volume)
        return (bar.verified and bar.regular_session and bar.unchanged_basis and
                all(math.isfinite(x) and x>0 for x in basic) and
                bar.low<=min(bar.open,bar.close)<=max(bar.open,bar.close)<=bar.high)

    @staticmethod
    def _validate_order(order,cutoff):
        if not all(math.isfinite(x) for x in (order.previous_close,order.stop,order.adv,order.sigma)):
            raise ValueError('Missing finite decision-time inputs')
        if not 0<order.stop<order.previous_close or order.adv<=0 or order.sigma<0 or not order.instrument.startswith('NSE:'):
            raise ValueError('Invalid NSE cash order sizing fields')
        if order.observed_at.tzinfo is None or order.observed_at>=cutoff:
            raise ValueError('Decision timestamp reached executable cutoff')

    def _fees(self,price,q,order,side,delivery):
        return _cost(price*q,side,delivery,q,order.adv,order.sigma)

    def _risk(self,entry,q,order):
        # Reserve the more expensive delivery-side scenario even for same-day paper trades.
        return q*(entry-order.stop)+self._fees(entry,q,order,'buy',True)+self._fees(order.stop,q,order,'sell',True)

    def _size(self,price,order,allocation,risk_budget):
        if price<=order.stop or allocation<=0 or risk_budget<=0:return 0
        low,high=0,math.floor(min(allocation/price,order.adv*.001,risk_budget/(price-order.stop)))
        while low<high:
            q=(low+high+1)//2
            risk=self._risk(price,q,order)
            debit=q*price+self._fees(price,q,order,'buy',True)
            if risk<=risk_budget and debit<=min(self.cash,allocation):low=q
            else:high=q-1
        return low

    def _exit(self,ticker,price,day,reason):
        position=self.positions.pop(ticker)
        q=position['q'];order=position['order']
        fee=self._fees(price,q,order,'sell',order.overnight or day!=position['day'])
        self.total_cost+=fee
        sale=price*q-fee
        self.settling.append((day,sale))
        self.turnover+=price*q
        self.log.append(dict(day=str(day),instrument=ticker,status='EXIT',reason=reason,q=q,price=price,
                             net_pnl_inr=sale-position['debit'],sell_cost_inr=fee))

    def step(self,day,bars,orders=()):
        """An invalid open position halts valuation. No synthetic recovery is applied."""
        if self.unresolved:raise ValueError('Portfolio stopped at an unresolved marked position')
        if not self.calendar.session(day) or self.day is not None and day!=self.calendar.following(self.day):
            raise ValueError('Consecutive verified trading sessions required')
        cutoff=datetime.combine(day,time(9),IST)
        for order in orders:self._validate_order(order,cutoff)
        for ticker,position in self.positions.items():
            bar=bars.get(ticker)
            if bar is None or not self._valid(bar) or abs(bar.previous_close-position['mark'])>.00500001:
                self.unresolved=dict(day=str(day),instrument=ticker,reason='Existing position cannot be priced on verified basis')
                return self.snapshot()
        self.cash+=sum(value for traded,value in self.settling if traded<day)
        self.settling=[(d,v) for d,v in self.settling if d>=day]
        self.day=day
        daily_risk=0.
        for ticker,pos in list(self.positions.items()):
            price=bars[ticker].open
            if price<=pos['order'].stop:
                self._exit(ticker,price,day,'Gap through stop')
                daily_risk+=max(0.,-self.log[-1]['net_pnl_inr'])
            else:daily_risk+=self._risk(price,pos['q'],pos['order'])
        if self.drawdown<.10:
            for order in orders:
                ticker=order.instrument
                if ticker in self.positions or len(self.positions)>=5:
                    self.log.append(dict(day=str(day),instrument=ticker,status='REJECTED',reason='Already held or position limit'))
                    continue
                bar=bars.get(ticker)
                if bar is None or not self._valid(bar) or abs(bar.previous_close-order.previous_close)>.00500001:
                    self.log.append(dict(day=str(day),instrument=ticker,status='REJECTED',reason='Unverified or illiquid opening bar'))
                    continue
                price=bar.open
                if abs(price/order.previous_close-1)>1.5*max(order.sigma,.002):
                    self.log.append(dict(day=str(day),instrument=ticker,status='REJECTED',reason='Opening gap exceeds predeclared limit'))
                    continue
                sector=sum(p['q']*bars[k].open for k,p in self.positions.items() if p['order'].sector==order.sector)
                cluster=sum(p['q']*bars[k].open for k,p in self.positions.items() if p['order'].risk_group==order.risk_group)
                gross=sum(p['q']*bars[k].open for k,p in self.positions.items())
                allocation=min(self.cash,.20*self.initial,.30*self.initial-sector,.40*self.initial-cluster,.60*self.initial-gross)
                q=self._size(price,order,allocation,min(.01*self.initial,.02*self.initial-daily_risk))
                if not q:
                    self.log.append(dict(day=str(day),instrument=ticker,status='REJECTED',reason='All-in risk, settled cash or exposure cap'))
                    continue
                risk=self._risk(price,q,order)
                # Buy-side STT/stamp for the eventual settlement product. Conservatively
                # reserve delivery costs before allocation. No subsequent fills fund this order.
                fee=self._fees(price,q,order,'buy',order.overnight)
                debit=q*price+fee
                self.cash-=debit
                self.turnover+=q*price
                self.total_cost+=fee
                daily_risk+=risk
                self.positions[ticker]=dict(order=order,q=q,day=day,mark=price,debit=debit)
                self.log.append(dict(day=str(day),instrument=ticker,status='BUY',q=q,price=price,
                                     reserved_risk_inr=risk,buy_cost_inr=fee))
        for ticker,pos in list(self.positions.items()):
            bar=bars[ticker]
            order=pos['order']
            if bar.low<=order.stop:self._exit(ticker,order.stop,day,'Stop touched within bar')
            elif not order.overnight:self._exit(ticker,bar.close,day,'Scheduled close')
            else:pos['mark']=bar.close
        liquidation=sum(p['mark']*p['q']-self._fees(p['mark'],p['q'],p['order'],'sell',True) for p in self.positions.values())
        self.equity=self.cash+sum(v for _,v in self.settling)+liquidation
        self.peak=max(self.peak,self.equity)
        self.drawdown=max(self.drawdown,1-self.equity/self.peak)
        return self.snapshot()

    def snapshot(self):
        return dict(capital_inr=self.initial,equity_inr=None if self.unresolved else self.equity,cash_inr=self.cash,
                    unsettled_inr=sum(v for _,v in self.settling),open_positions=len(self.positions),
                    charges_inr=self.total_cost,turnover_inr=self.turnover,max_drawdown=self.drawdown,
                    realised_pnl_inr=sum(r.get('net_pnl_inr',0.) for r in self.log),
                    no_trade_value_inr=self.initial,research_only=True,unresolved=self.unresolved,log=list(self.log))
