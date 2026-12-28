"""Research-only NSE daily bar paper execution with native shared cash and order sizing."""
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, time
import math

import numpy as np

from src.intelligence.daily.calendar import IST
from src.intelligence.p7_reward import _cost
from src.intelligence.p8_portfolio import Bar, Order, Replay

from barriers import levels, outside_gap


def leg_cost(price, quantity, side, adv, sigma, stress=0., delivery=True):
    """Vector form of native reviewed Groww cost for research labels and payoff."""
    value = np.asarray(price) * quantity
    brokerage = np.minimum(20., np.minimum(.025 * value, np.maximum(5., .001 * value)))
    dp = (3.5 + 16.5 * (value >= 100.)) if delivery and side == "sell" else 0.
    taxable = brokerage + dp + value * (.0000307 + .000001 + .000001)
    stt = value * (.001 if delivery else (.00025 if side == "sell" else 0))
    stamp = value * (.00015 if delivery else .00003) if side == "buy" else 0.
    return 1.18 * taxable + stt + stamp + value * (.001 + .5*sigma*np.sqrt(quantity/adv) + stress)


def planned_size(ceiling, stop, adv, sigma, *, capital=1000., stress=0., delivery=True):
    if not (all(math.isfinite(x) and x > 0 for x in (ceiling, stop, adv, capital))
            and math.isfinite(sigma) and sigma >= 0 and stop < ceiling):
        return 0, 0.
    capacity = min(.20*capital/ceiling, adv*.001, .01*capital/(ceiling-stop))
    q = math.floor(capacity)
    for qty in range(q, 0, -1):
        buy = float(leg_cost(ceiling, qty, "buy", adv, sigma, stress, delivery))
        loss = qty*(ceiling-stop) + buy + float(leg_cost(stop, qty, "sell", adv, sigma, stress, delivery))
        if loss <= .01*capital and qty*ceiling + buy <= .20*capital:
            return qty, loss
    return 0, 0.


class Calendar:
    def __init__(self, days):
        self.slots = {day: i for i, day in enumerate(days)}
        self.follow = dict(zip(days, days[1:]))

    def session(self, day):
        return day in self.slots

    def following(self, day):
        return self.follow.get(day)


class OpportunityReplay(Replay):
    """Native cash, size and exit receipts with frozen stop, target and expiry."""
    def __init__(self, capital, calendar, *, stress=0., optimistic=False):
        super().__init__(capital, calendar)
        self.stress = stress
        self.optimistic = optimistic

    def cost(self, price, q, side, adv, sigma, delivery=True):
        return _cost(price*q, side, delivery, q, adv, sigma) + price*q*self.stress

    def _fees(self, price, q, order, side, delivery):
        return self.cost(price, q, side, order.adv, order.sigma, delivery)

    def settle(self, day):
        cutoff = self.calendar.slots[day] - 2
        self.cash += sum(value for traded, value in self.settling if self.calendar.slots[traded] <= cutoff)
        self.settling = [(traded, value) for traded, value in self.settling if self.calendar.slots[traded] > cutoff]

    def step(self, day, bars, plans=()):
        if self.unresolved or not self.calendar.session(day) or (
                self.day is not None and self.calendar.following(self.day) != day):
            raise ValueError("Replay requires a complete, ordered regular-session clock")
        self.day = day
        self.settle(day)
        for asset, position in tuple(self.positions.items()):
            bar = bars.get(asset)
            if (bar is None or not self._valid(bar) or abs(bar.previous_close-position["mark"]) > .00500001
                    or bar.volume < position["q"]):
                self.unresolved = dict(day=str(day), instrument=asset, reason="Unverified held price or insufficient observed volume")
                return
        risk_used = 0.
        for asset in tuple(self.positions):
            pos = self.positions[asset]
            price = bars[asset].open
            if price <= pos["order"].stop:
                self.close(asset, price, day, "stop_gap")
                risk_used += max(0., -self.log[-1]["net_pnl_inr"])
            elif price >= pos["target"]:
                self.close(asset, pos["target"], day, "target_gap_limit")
            else:
                risk_used += self._risk(price, pos["q"], pos["order"])
        for row in plans:
            asset = "NSE:" + row.isin
            bar = bars.get(asset)
            if self.drawdown >= .10:
                self.reject(day, asset, "drawdown_limit")
                continue
            if asset in self.positions or len(self.positions) >= 5:
                self.reject(day, asset, "already_held_or_position_limit")
                continue
            if (bar is None or not self._valid(bar)
                    or abs(bar.previous_close-row.origin_close) > .00500001):
                self.reject(day, asset, "unavailable_or_unverified_entry_bar")
                continue
            sigma = -row.negative_volatility20
            gap = min(.035, 1.5*max(sigma, .002))
            if outside_gap(bar.open, row.origin_close, gap):
                self.reject(day, asset, "opening_gap")
                continue
            ceiling = row.origin_close*(1+gap)
            assumed_stop, _ = levels(ceiling, row.stop_pct, row.target_pct, .05)
            cap, _ = planned_size(ceiling, float(assumed_stop), row.adv20, sigma,
                                  capital=self.initial, stress=self.stress)
            stop, target = map(float, levels(bar.open, row.stop_pct, row.target_pct, .05))
            if not math.isfinite(stop):
                self.reject(day, asset, "invalid_rounded_barrier")
                continue
            order = Order(asset, "unknown", "unknown", datetime.combine(date.fromisoformat(row.session), time(18), IST),
                          row.origin_close, stop, row.adv20, sigma, True)
            self._validate_order(replace(order, previous_close=bar.open), datetime.combine(day, time(9), IST))
            existing_gross = sum(bar_for(bars, k).open*p["q"] for k, p in self.positions.items())
            # With missing sector/cluster classifications all holdings are assigned
            # to the same conservative bucket, as in the native replay.
            allocation = min(self.cash, .20*self.initial, .30*self.initial-existing_gross)
            q = min(cap, self._size(bar.open, order, allocation, min(.01*self.initial, .02*self.initial-risk_used)))
            if hasattr(row, "eligible_qty"):
                if not 0 < row.eligible_qty <= q:
                    self.reject(day, asset, "economic_size_unavailable")
                    continue
                q = int(row.eligible_qty)
            if q <= 0:
                self.reject(day, asset, "risk_cash_or_exposure")
                continue
            if bar.volume < 2*q:
                # Actual daily volume is ex-post evidence, never a sizing input.
                self.reject(day, asset, "insufficient_daily_fill_evidence")
                continue
            buy = self._fees(bar.open, q, order, "buy", True)
            price_value = bar.open*q
            risk = self._risk(bar.open, q, order)
            risk_used += risk
            self.cash -= price_value+buy
            self.total_cost += buy
            self.turnover += price_value
            self.positions[asset] = dict(order=order, q=q, day=day, mark=bar.open,
                                        debit=price_value+buy, cost_in=buy, initial=bar.open,
                                        target=target, horizon=row.horizon)
            self.log.append(dict(day=str(day), instrument=asset, status="BUY", q=q, price=bar.open,
                                 buy_cost_inr=buy, planned_risk=risk, committed_ceiling=ceiling,
                                 origin_qty_cap=cap, target=target, stop=stop))
        for asset, pos in tuple(self.positions.items()):
            bar = bars[asset]
            stop_hit = bar.low <= pos["order"].stop
            target_hit = bar.high >= pos["target"]
            held = self.calendar.slots[day] - self.calendar.slots[pos["day"]] + 1
            if stop_hit and (not target_hit or not self.optimistic):
                self.close(asset, pos["order"].stop, day, "ambiguous_stop" if target_hit else "stop")
            elif target_hit:
                self.close(asset, pos["target"], day, "ambiguous_target" if stop_hit else "target")
            elif held >= pos["horizon"]:
                self.close(asset, bar.close, day, "expiry")
            else:
                pos["mark"] = bar.close
        liquidation = sum(p["q"]*p["mark"]-self._fees(p["mark"], p["q"], p["order"], "sell", True)
                          for p in self.positions.values())
        self.equity = self.cash + sum(value for _, value in self.settling) + liquidation
        self.peak = max(self.peak, self.equity)
        self.drawdown = max(self.drawdown, 1-self.equity/self.peak)

    def reject(self, day, asset, why):
        self.log.append(dict(day=str(day), instrument=asset, status="REJECTED", reason=why))

    def close(self, asset, price, day, why):
        pos = self.positions[asset]
        days = self.calendar.slots[day] - self.calendar.slots[pos["day"]] + 1
        self._exit(asset, price, day, why)
        self.log[-1].update(holding=days, gross_inr=(price-pos["initial"])*pos["q"])


def bar_for(bars, key):
    return bars[key]


def affordable(frame, stress=0.):
    price = frame.origin_close.to_numpy(float)
    sigma = -frame.negative_volatility20.to_numpy(float)
    gap = np.minimum(.035, 1.5*np.maximum(sigma, .002))
    cap = price*(1+gap)
    stop, _ = levels(cap, frame.stop_pct, frame.target_pct, .05)
    adv = frame.adv20.to_numpy(float)
    buy = leg_cost(cap, 1, "buy", adv, sigma, stress)
    sell = leg_cost(stop, 1, "sell", adv, sigma, stress)
    return ((cap+buy <= 200) & (cap-stop+buy+sell <= 10) & (adv >= 1000) & ~frame.crosses_special)


def replay(primary, fixed, atr, regular, bars, entry_start, exit_stop):
    days = [date.fromisoformat(day) for day in regular if entry_start <= day <= exit_stop]
    start_days = {str(day): i for i, day in enumerate(days)}
    calendar = Calendar(days)
    outcomes, details = {}, {}
    for name, frame, factor in (("model", primary, "expected_net_pct"), ("factor_fixed", fixed, "factor"),
                                ("atr", atr, "atr_rank"), ("no_trade", None, None)):
        for variant in ("base", "adverse", "target_first"):
            stress = .0015 if variant == "adverse" else 0.
            sim = OpportunityReplay(1000., calendar, stress=stress, optimistic=variant=="target_first")
            proposed = {}
            if frame is not None:
                feasible = frame.loc[affordable(frame, stress)]
                if name == "model":
                    feasible = feasible.loc[feasible.expected_net_pct > 0]
                feasible = feasible.loc[feasible[factor].notna()].sort_values(
                    ["entry_session", factor, "isin"], ascending=[True, False, True], kind="stable")
                proposed = {day: list(g.head(3).itertuples(index=False))
                            for day, g in feasible.groupby("entry_session", sort=False) if day in start_days}
            submitted, holdings, identities = 0, [], {}
            peak_exposure = 0.
            for day in days:
                orders = proposed.get(str(day), ())
                for row in orders:
                    identities.setdefault("NSE:" + row.isin, (row.isin, row.symbol))
                identifiers = {("NSE:" + row.isin) for row in orders} | set(sim.positions)
                quote = {}
                for key in identifiers:
                    isin, symbol = identities[key]
                    observation = bars.get((str(day), isin, symbol))
                    if observation is not None:
                        quote[key] = Bar(*observation, True, True, True)
                submitted += len(orders)
                sim.step(day, quote, orders)
                if sim.unresolved:
                    break
                for key, ident in tuple(identities.items()):
                    if key not in sim.positions:
                        del identities[key]
                holdings.append(len(sim.positions))
                peak_exposure = max(peak_exposure, sum(p["q"]*p["mark"] for p in sim.positions.values()))
            snap = sim.snapshot()
            fills = [r for r in sim.log if r["status"] == "BUY"]
            closed = [r for r in sim.log if r["status"] == "EXIT"]
            gains = sum(max(0, r["net_pnl_inr"]) for r in closed)
            losses = sum(max(0, -r["net_pnl_inr"]) for r in closed)
            net = sum(r["net_pnl_inr"] for r in closed)
            gross = sum(r["gross_inr"] for r in closed)
            complete = not (sim.unresolved or sim.positions)
            if complete and not (math.isclose(gross-sim.total_cost, net, abs_tol=1e-8)
                    and math.isclose(sim.cash+snap["unsettled_inr"], 1000+net, abs_tol=1e-8)):
                raise ValueError("Portfolio settlement or gross-to-net mismatch")
            net_by_day = {str(day):0. for day in days}
            for item in closed:
                net_by_day[item["day"]] += item["net_pnl_inr"]
            win = [x["net_pnl_inr"] for x in closed if x["net_pnl_inr"] > 0]
            lost = [-x["net_pnl_inr"] for x in closed if x["net_pnl_inr"] < 0]
            key = f"{name}_{variant}"
            details[key] = sim.log
            outcomes[key] = dict(proposed=sum(map(len, proposed.values())), submitted=submitted,
                fills=len(fills), closed=len(closed), trade_dates=len({r["day"] for r in fills}),
                rejections=dict(Counter(r["reason"] for r in sim.log if r["status"]=="REJECTED")),
                exit_reasons=dict(Counter(r["reason"] for r in closed)),
                average_holding=(sum(r["holding"] for r in closed)/len(closed) if closed else None),
                gross=gross, fees=sim.total_cost, buy_fees=sum(x["buy_cost_inr"] for x in fills),
                sell_fees=sum(x["sell_cost_inr"] for x in closed), net=net, peak_exposure=peak_exposure,
                turnover=sim.turnover, drawdown=sim.drawdown, profit_factor=gains/losses if losses else None,
                payoff_ratio=(np.mean(win)/np.mean(lost) if win and lost else None),
                closing_cash=sim.cash, unsettled=snap["unsettled_inr"], open_positions=len(sim.positions),
                unresolved=sim.unresolved, cash_reconciled=bool(complete), net_by_day=net_by_day,
                max_planned_risk=max((r["planned_risk"] for r in fills), default=0.),
                observed_fills=0)
    return outcomes, details


def capital_screen(frame, probabilities, gross, capital=1000., stress=0., *, opening=None, reserved=None):
    """Independent pre-entry capacity. Shared-cash replay still governs actual fills."""
    import pandas as pd
    if not np.isfinite(capital) or capital <= 0 or not np.isfinite(stress) or stress < 0:
        raise ValueError("Invalid capital or cost stress")
    p = np.asarray(probabilities, float)
    gross = np.asarray(gross, float)
    if (p.shape != (len(frame), 3) or gross.shape != p.shape or not np.isfinite(gross).all()
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(1), 1., atol=1e-10, rtol=0)):
        raise ValueError("Invalid conditional inputs")
    sigma = -frame.negative_volatility20.to_numpy(float)
    adv = frame.adv20.to_numpy(float)
    reference = frame.origin_close.to_numpy(float)
    gap = np.minimum(.035, 1.5*np.maximum(sigma, .002))
    ceiling = reference*(1+gap)
    # Plan at the highest executable tick. Reserve cash at the unrounded cap.
    entry = np.floor(ceiling*20+1e-9)/20
    if opening is not None:
        if reserved is None:
            raise ValueError("Opening sizing requires a pre-entry reservation")
        entry = np.asarray(opening, float)
    stop, target = levels(entry, frame.stop_pct.to_numpy(float), frame.target_pct.to_numpy(float), .05)
    ok = (frame.admitted & ~frame.crosses_special).to_numpy(bool)
    ok &= ~outside_gap(entry, reference, gap)
    if opening is not None:
        ok &= np.abs(entry*20-np.rint(entry*20)) < 1e-8
    ok &= np.isfinite(entry+stop+target+adv+sigma) & (adv > 0) & (sigma >= 0) & (entry > 0)
    # Use the planned limit, historical gap loss if worse, and conditional expiry mean.
    exits = np.column_stack((target, np.minimum(stop, entry*(1+gross[:,1])),
                             np.clip(entry*(1+gross[:,2]), stop, target)))
    ok &= exits[:,1] > 0
    cap = np.zeros(len(frame), dtype=int)
    cap[ok] = np.floor(np.minimum(.20*capital/ceiling[ok], .001*adv[ok])).astype(int)
    if opening is not None:
        held = np.asarray(reserved)
        if held.shape != cap.shape or held.dtype.kind not in "iu" or (held < 0).any():
            raise ValueError("Invalid reserved shares")
        cap = np.minimum(cap, held)
    target_min = np.zeros_like(cap)
    cash, risk, viable, minimum = [np.zeros_like(cap) for _ in range(4)]
    # Enumerate integer sizes since sell DP jumps at INR 100.
    def amounts(i, q):
        value = entry[i]*q
        buy = leg_cost(entry[i], q, "buy", adv[i], sigma[i], stress)
        fees = buy[:,None] + leg_cost(exits[i], q[:,None], "sell", adv[i,None], sigma[i,None], stress)
        net = (exits[i]-entry[i,None])*q[:,None]-fees
        return value+buy, net, (net*p[i]).sum(1), (fees*p[i]).sum(1)
    for start in range(0, len(cap), 2048):
        sizes = cap[start:start+2048]
        i = np.repeat(np.arange(start, start+len(sizes)), sizes)
        q = np.arange(1,len(i)+1)-np.repeat(np.cumsum(sizes)-sizes,sizes)
        debit, net, ev, _ = amounts(i,q)
        paid = ceiling[i]*q + leg_cost(ceiling[i], q, "buy", adv[i], sigma[i], stress) <= .20*capital
        safe = paid & (-net[:,1] <= .01*capital)
        good = safe & (ev > 0) & (net[:,0] > 0)
        possible = np.flatnonzero(safe & (net[:,0] > 0) & (net[:,0]*(1-p[i,2])+p[i,2]*net[:,2] > 0))
        if len(possible):
            keys, loc = np.unique(i[possible], return_index=True)
            target_min[keys] = q[possible[loc]]
        for dest,mask in ((cash,paid),(risk,safe),(viable,good)):
            np.maximum.at(dest,i[mask],q[mask])
        first = np.flatnonzero(good)
        if len(first):
            keys, loc = np.unique(i[first], return_index=True)
            minimum[keys] = q[first[loc]]
    size = np.where(viable, viable, risk)
    i = np.flatnonzero(size)
    q = size[i]
    _, net, ev, costs = amounts(i,q)
    win, loss, expiry = net.T
    # Hold expiry mass fixed while transferring probability between stop and target.
    be = np.divide(-((1-p[i,2])*loss+p[i,2]*expiry), win-loss,
                   out=np.full_like(win,np.nan), where=win>loss)
    result = pd.DataFrame(dict(entry_tick=entry, cash_qty=cash, risk_qty=risk, eligible_qty=viable,
                               minimum_viable_qty=minimum, minimum_target_qty=target_min), index=frame.index)
    result["economic_reason"] = np.select(
        [~ok, cash == 0, risk == 0, target_min == 0, viable == 0],
        ["invalid_or_blocked", "cash_or_liquidity", "risk_limit", "unreachable_break_even",
         "nonpositive_expectancy"], default="eligible")
    for name, value in dict(gross_profit=(target[i]-entry[i])*q, net_profit=win, net_loss=-loss,
                            break_even=be, costs=costs, expected_net=ev,
                            expected_return=ev/(entry[i]*q)).items():
        a = np.full(len(frame),np.nan)
        a[i] = value
        result[name] = a
    return result

