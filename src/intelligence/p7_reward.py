"""Single-stock, fully funded NSE cash replay for research. No broker or learner."""
from dataclasses import dataclass
from datetime import date
from math import floor, isfinite, sqrt


def _cost(value, side, delivery, quantity, adv, sigma):
    """Groww ordinary resident cash scenario, pricing reviewed 2 Dec 2026.

    No historical contract-note claim. Conservative standard DP category.
    The spread, impact and slippage are simulated execution costs.
    """
    brokerage = min(20., .025 * value, max(5., .001 * value))
    dp = (3.5 + (16.5 if value >= 100 else 0.)) if delivery and side == 'sell' else 0.
    taxable = brokerage + dp + value * (.0000307 + .000001 + .000001)
    stt = value * (.001 if delivery else (.00025 if side == 'sell' else 0))
    stamp = value * (.00015 if delivery else .00003) if side == 'buy' else 0.
    statutory_and_broker = 1.18 * taxable + stt + stamp
    friction = value * (.001 + .5 * sigma * sqrt(quantity / adv))
    return statutory_and_broker + friction


@dataclass(frozen=True)
class Observation:
    day: date
    close: float
    adv20: float  # Prior 20-session mean daily shares
    sigma20: float  # Prior 20-session daily return standard deviation as a fraction


@dataclass(frozen=True)
class Bar:
    day: date
    previous_close: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    ordinary_continuous_session: bool
    basis_verified: bool


class CashReplay:
    """Commit an action on the visible session, then reveal the next verified bar."""
    def __init__(self, capital, observation, calendar):
        if not isfinite(capital) or capital <= 0:
            raise ValueError('Positive finite paper capital required')
        if not calendar.session(observation.day):
            raise ValueError('Unknown or closed initial session')
        self._validate_observation(observation)
        self.calendar = calendar
        self.observation = observation
        self.start = self.cash = self.equity = self.peak = float(capital)
        self.position = self.order = None
        self.max_drawdown = self.total_cost = self.turnover = 0.
        self.journal = []

    @staticmethod
    def _validate_observation(obs):
        if not all(isfinite(v) for v in (obs.close,obs.adv20,obs.sigma20)) or min(obs.close,obs.adv20)<=0 or obs.sigma20<0:
            raise ValueError('Verified close, positive historical liquidity and finite volatility required')

    def commit(self, action, stop=None):
        if self.order is not None:
            raise ValueError('A decision is already committed for this session')
        if action not in (('HOLD','EXIT') if self.position else ('BUY','NO TRADE')):
            raise ValueError('Action is unavailable for this position')
        if action=='BUY' and (stop is None or not isfinite(stop) or not 0 < stop < self.observation.close):
            raise ValueError('A stop below the visible close is required')
        # Number of shares is capped again at execution to handle overnight gaps.
        self.order = (action,stop)

    def _size(self, price, stop):
        if price <= stop:
            return 0
        obs = self.observation
        low, high = 0, floor(min(.2*self.equity/price,.001*obs.adv20,.01*self.equity/(price-stop)))
        while low < high:
            q = (low + high + 1)//2
            fees = _cost(q*price,'buy',True,q,obs.adv20,obs.sigma20)+_cost(q*stop,'sell',True,q,obs.adv20,obs.sigma20)
            if q*price+fees <= min(self.cash,.2*self.equity) and q*(price-stop)+fees <= .01*self.equity:
                low=q
            else:
                high=q-1
        return low

    def advance(self, bar, next_observation):
        if self.order is None:
            raise ValueError('Commit a decision before revealing the next bar')
        if bar.day != self.calendar.following(self.observation.day) or next_observation.day != bar.day:
            raise ValueError('Consecutive verified NSE sessions required')
        self._validate_observation(next_observation)
        values=(bar.open,bar.high,bar.low,bar.close,bar.previous_close,bar.volume)
        if not all(isfinite(v) and v>0 for v in values) or not bar.low <= min(bar.open,bar.close) <= max(bar.open,bar.close) <= bar.high:
            raise ValueError('Incomplete, suspended or invalid OHLCV')
        if (not bar.basis_verified or not bar.ordinary_continuous_session or
            abs(bar.previous_close-self.observation.close)>.005 or abs(bar.close-next_observation.close)>.005):
            raise ValueError('Unverified corporate-action basis or execution session; replay paused')
        obs = self.observation
        old_equity, old_peak = self.equity, self.peak
        old_dd = 1-old_equity/old_peak
        action, stop = self.order
        q = self._size(bar.open,stop) if action=='BUY' else 0
        existing_exit = self.position and (action=='EXIT' or bar.low<=self.position['stop'])
        if existing_exit and self.position['q'] > min(.001*obs.adv20,bar.volume):
            raise ValueError('Exit exceeds available liquidity; replay outcome unresolved')
        if q and q*(2 if bar.low<=stop else 1)>bar.volume:
            raise ValueError('Reported volume cannot support the simulated execution')
        self.order = None
        purchased = q*bar.open
        sold = cost = 0.
        status = action
        if q:
            self.position = dict(q=q,entry=bar.open,day=bar.day,stop=stop)
            self.cash -= purchased
        elif action=='BUY':
            status='Unfilled under cash, risk or liquidity limits'
        pos = self.position
        if pos:
            quantity = pos['q']
            stop_hit = bar.open <= pos['stop'] or bar.low <= pos['stop']
            exit_price = bar.open if action=='EXIT' or bar.open<=pos['stop'] else pos['stop']
            # An ordinary liquid session is required. Gaps cross stops at the open.
            if action=='EXIT' or stop_hit:
                sold = quantity * exit_price
                cost += _cost(sold,'sell',pos['day']!=bar.day,quantity,obs.adv20,obs.sigma20)
                self.cash += sold
                self.position = None
                status = 'Exited at open' if action=='EXIT' else 'Stop executed'
            if purchased:
                cost += _cost(purchased,'buy',self.position is not None,q,obs.adv20,obs.sigma20)
        self.cash -= cost
        self.total_cost += cost
        self.turnover += purchased+sold
        self.equity = self.cash
        if self.position:
            q = self.position['q']
            value = q * bar.close
            # Mark to estimated liquidation after costs, including overnight DP.
            self.equity += value-_cost(value,'sell',True,q,next_observation.adv20,next_observation.sigma20)
        self.peak=max(old_peak,self.equity)
        dd = 1-self.equity/self.peak
        self.max_drawdown=max(self.max_drawdown,dd)
        net_change = (self.equity-old_equity)/self.start
        concentration=(self.position['q']*bar.close/self.equity) if self.position else 0.
        concentration_penalty=.001*max(0.,concentration-.10)**2
        reward = net_change - .25*max(0.,dd-old_dd) - .0001*(purchased+sold)/self.start - concentration_penalty
        row = dict(decision_session=str(obs.day),execution_session=str(bar.day),action=action,status=status,
                   buy_value=purchased,sell_value=sold,cost_inr=cost, cash=self.cash,equity=self.equity,
                   shares_held=self.position['q'] if self.position else 0,drawdown=dd,
                   max_drawdown=self.max_drawdown,net_change_fraction=net_change,reward=reward,no_trade_reward=0.,
                   concentration=concentration,concentration_penalty=concentration_penalty)
        self.observation=next_observation
        self.journal.append(row)
        return row
