"""Long-only causal market replay, separate from the user's normal paper account."""
from dataclasses import dataclass,field
import pandas as pd
from src.quant.market import charges


@dataclass
class Replay:
    bars: pd.DataFrame
    initial_cash: float=100000.
    cursor: int=24
    cash: float=field(init=False)
    position: dict|None=None
    pending: dict|None=None
    journal: list=field(default_factory=list)
    orders: list=field(default_factory=list)
    exit_pending: bool=False

    def __post_init__(self):
        from src.quant.validation import dataset
        dataset(self.bars,1) # Validate OHLCV; does not expose future feature values.
        self.bars=self.bars.reset_index(drop=True).copy()
        if len(self.bars)<26 or not 24<=self.cursor<len(self.bars): raise ValueError('Replay needs at least 26 bars and a valid starting cursor')
        if self.initial_cash<=0: raise ValueError('Positive virtual capital required')
        self.cash=self.initial_cash

    @property
    def visible(self): return self.bars.iloc[:self.cursor+1].copy()

    def queue(self,entry_low,entry_high,stop,target,quantity):
        if self.pending or self.position: raise ValueError('Finish the existing order/position first')
        if not 0<stop<entry_low<=entry_high<target or quantity<1 or int(quantity)!=quantity: raise ValueError('Invalid long order bounds/quantity')
        fee=charges(entry_high,stop,int(quantity),asof=max(str(self.visible.iloc[-1].timestamp)[:10],'2024-10-01'))['total']
        if (entry_high-stop)*quantity+fee>self.cash*.02: raise ValueError('Replay risk exceeds 2% of cash including estimated charges')
        if entry_high*quantity+fee>self.cash: raise ValueError('Insufficient fully funded paper cash')
        self.pending=dict(entry_low=entry_low,entry_high=entry_high,stop=stop,target=target,quantity=int(quantity),created_at=str(self.visible.iloc[-1].timestamp))

    def request_close(self):
        if not self.position: raise ValueError('No open replay position')
        self.exit_pending=True

    def _close(self,price,reason,bar):
        p=self.position
        fees=charges(p['entry'],price,p['quantity'],asof=str(bar.timestamp)[:10])
        gross=(price-p['entry'])*p['quantity']
        trade=dict(p,exit=price,exit_at=str(bar.timestamp),reason=reason,gross_pnl=gross,charges=fees['total'],net_pnl=gross-fees['total'],mode='REPLAY')
        self.cash+=price*p['quantity']-fees['total'];self.journal.append(trade)
        self.position=None;self.exit_pending=False

    def step(self):
        if self.cursor+1>=len(self.bars): return dict(done=True,reason='End of recorded data; no future candles invented')
        self.cursor+=1;bar=self.bars.iloc[self.cursor]
        if str(bar.timestamp)[:10]<'2024-10-01': raise ValueError('Replay requires a historical fee schedule before October 2024')
        if self.position and self.exit_pending: self._close(float(bar.open),'Requested exit at next open',bar)
        if self.pending:
            order=self.pending;self.pending=None
            if order['entry_low']<=bar.open<=order['entry_high']:
                self.position=dict(entry=float(bar.open),entry_at=str(bar.timestamp),quantity=order['quantity'],stop=order['stop'],target=order['target'])
                self.cash-=bar.open*order['quantity'];self.orders.append(dict(order,status='FILLED',fill=float(bar.open),at=str(bar.timestamp)))
            else: self.orders.append(dict(order,status='CANCELLED',reason='Next open outside entry zone',at=str(bar.timestamp)))
        if self.position:
            p=self.position
            if bar.open<=p['stop']: self._close(float(bar.open),'Gap below stop',bar)
            elif bar.low<=p['stop']: self._close(p['stop'],'Stop first when stop and target share a candle',bar)
            elif bar.open>=p['target']: self._close(float(bar.open),'Gap above target',bar)
            elif bar.high>=p['target']: self._close(p['target'],'Target',bar)
        return dict(done=False,asof=str(bar.timestamp),position=self.position)

    def snapshot(self):
        mark=float(self.visible.iloc[-1].close)
        invested=mark*self.position['quantity'] if self.position else 0.
        return dict(mode='REPLAY; separate virtual account',asof=str(self.visible.iloc[-1].timestamp),cash=self.cash,equity_before_open_exit_costs=self.cash+invested,
                    open_position=self.position,orders=self.orders,closed_trades=self.journal,future_bars_hidden=True)
