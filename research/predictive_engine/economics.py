"""Use the native TradeIntel shared-cash simulator on sealed, hypothetical bars."""
from collections import Counter
from datetime import date, datetime, time
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from src.intelligence.daily.calendar import IST
from src.intelligence.p7_reward import _cost
from src.intelligence.p8_portfolio import Bar, Order, Replay
from engine import matrix
from fit_models import weights


class ArchiveCalendar:
    def __init__(self, dates):
        self.dates = set(dates)
        self.follow = dict(zip(dates, dates[1:]))

    def session(self, day):
        return day in self.dates

    def following(self, day):
        return self.follow.get(day)


class OriginSizedReplay(Replay):
    """Commit the quantity ceiling at prior close, then let native replay reduce it."""
    def __init__(self, capital, calendar, spread_stress):
        super().__init__(capital, calendar)
        self.spread_stress = spread_stress

    def _fees(self, price, q, order, side, delivery):
        return super()._fees(price, q, order, side, delivery) + price * q * self.spread_stress

    def _size(self, price, order, allocation, risk_budget):
        origin_cap = super()._size(order.previous_close, order, min(self.initial * .20, self.cash),
                                   self.initial * .01)
        return min(origin_cap, super()._size(price, order, allocation, risk_budget))


def estimated_leg(price, qty, side, delivery, adv, sigma):
    return _cost(price * qty, side, delivery, qty, adv, sigma)


def origin_affordable(frame):
    """One-share eligibility under the same conservative delivery risk reserve."""
    result = pd.Series(False, index=frame.index)
    candidates = frame.loc[frame.origin_close.between(1, 200) & frame.adv20.ge(1000)
                           & frame.negative_volatility20.le(0)]
    for row in candidates.itertuples():
        p, vol = row.origin_close, -row.negative_volatility20
        stop = p * (1 - min(.20, max(.01, vol)))
        buy = estimated_leg(p, 1, "buy", True, row.adv20, vol)
        loss = p - stop + buy + estimated_leg(stop, 1, "sell", True, row.adv20, vol)
        result.at[row.Index] = (p + buy <= 200 and loss <= 10)
    return result


def scenario_labels(frame, affordable):
    """The signed price-bar target is defined only when a one-share fill is admissible."""
    target = pd.Series(np.nan, index=frame.index)
    candidate = frame.loc[affordable & frame.target.notna() & frame.entry_volume.ge(2)]
    for row in candidate.itertuples():
        p, vol = row.origin_close, -row.negative_volatility20
        stop = p * (1 - min(.20, max(.01, vol)))
        op = row.entry_open
        if op <= stop or abs(op / p - 1) > 1.5 * max(vol, .002):
            continue
        buy_risk = estimated_leg(op, 1, "buy", True, row.adv20, vol)
        if op + buy_risk > 200 or op - stop + buy_risk + estimated_leg(stop, 1, "sell", True, row.adv20, vol) > 10:
            continue
        ex = stop if row.entry_low <= stop else row.entry_close
        cost = (estimated_leg(op, 1, "buy", False, row.adv20, vol) +
                estimated_leg(ex, 1, "sell", False, row.adv20, vol))
        target.at[row.Index] = (ex - op - cost) / op
    return target


def fit_economic(bundle, frame, protocol, ledger):
    affordable = origin_affordable(frame)
    labels = scenario_labels(frame, affordable)
    sample = frame.loc[labels.notna()]
    labels = labels.dropna()
    status = dict(scenario_rows=len(sample), dates=sample.session.nunique(),
                  positive=int(labels.gt(0).sum()), nonpositive=int(labels.le(0).sum()))
    if status["dates"] < 50 or min(status["positive"], status["nonpositive"]) < 100:
        return status | {"fitted": False, "reason": "Insufficient two-class historical one-share scenario evidence"}
    matrix_data = matrix(bundle, "residual", sample)
    w = weights(sample)
    bundle["models"]["net"] = ledger.fit("scenario_net_ridge", Ridge(**protocol["estimators"]["ridge"]),
                                          matrix_data, labels, w)
    bundle["models"]["profit"] = ledger.fit("scenario_profit_direction", LogisticRegression(**protocol["estimators"]["logistic"]),
                                             matrix_data, labels.gt(0), w)
    return status | {"fitted": True}


def add_economic(bundle, frame, predictions, affordable):
    predictions["expected_net_return"] = np.nan
    predictions["hypothetical_profit_probability"] = np.nan
    supported = affordable & predictions.eligible
    if "net" in bundle["models"] and supported.any():
        x = matrix(bundle, "residual", frame.loc[supported])
        predictions.loc[supported, "expected_net_return"] = bundle["models"]["net"].predict(x)
        predictions.loc[supported, "hypothetical_profit_probability"] = bundle["models"]["profit"].predict_proba(x)[:, 1]
    return predictions


def replay(frame, entry_days, paper):
    days = [date.fromisoformat(day) for day in entry_days]
    calendar = ArchiveCalendar(days)
    allocated = paper["allocation"]
    assert allocated == paper["capital"] * .20 and paper["all_in_risk"] == paper["capital"] * .01
    policies = ["challenger", "price_volume", "low_vol_liquidity", "no_trade"]
    grouped = dict(tuple(frame.groupby("label_end", sort=True)))
    results, all_logs, legs = {}, {}, {}
    for stress in (0., paper["adverse_extra_bps_per_leg"] / 10000):
        for name in policies:
            sim = OriginSizedReplay(paper["capital"], calendar, stress)
            log_name = name + ("_adverse" if stress else "")
            proposed = 0
            for day in days:
                group = grouped.get(str(day))
                chosen = []
                if name != "no_trade" and group is not None:
                    opportunity = group.loc[group.origin_affordable & group.eligible]
                    if name == "challenger":
                        opportunity = opportunity.loc[opportunity.p.ge(.5) & opportunity.expected_net_return.gt(0)]
                        score = "expected_net_return"
                    elif name == "price_volume":
                        score = "control_p"
                    else:
                        score = "factor"
                    chosen = list(opportunity.sort_values([score, "isin"], ascending=[False, True])
                                  .head(paper["top_k"]).itertuples(index=False))
                bars, orders = {}, []
                for row in chosen:
                    inst = f"NSE:{row.isin}"
                    stop = row.origin_close * (1 - min(.20, max(.01, -row.negative_volatility20)))
                    origin = datetime.combine(date.fromisoformat(row.session), time(18), IST)
                    orders.append(Order(inst, "unknown", "unknown", origin, row.origin_close, stop,
                                        row.adv20, -row.negative_volatility20))
                    observed = bool(math.isfinite(row.target) and math.isfinite(row.entry_open)
                                    and row.entry_open > 0 and row.entry_volume >= 2 * allocated / row.entry_open)
                    bars[inst] = Bar(row.entry_official_previous_close, row.entry_open, row.entry_high,
                                     row.entry_low, row.entry_close, row.entry_volume, observed, True, observed)
                proposed += len(orders)
                sim.step(day, bars, orders)
            fills = [row for row in sim.log if row["status"] == "BUY"]
            exits = [row for row in sim.log if row["status"] == "EXIT"]
            rejected = Counter(row["reason"] for row in sim.log if row["status"] == "REJECTED")
            buy_value = sum(r["price"] * r["q"] for r in fills)
            sale_value = sum(r["price"] * r["q"] for r in exits)
            gross = sale_value - buy_value
            terminal = sim.snapshot()
            fees = terminal["charges_inr"]
            if (len(fills) != len(exits) or not math.isclose(gross - fees, terminal["realised_pnl_inr"], abs_tol=1e-8)
                    or not math.isclose(terminal["cash_inr"] + terminal["unsettled_inr"], paper["capital"] + gross - fees, abs_tol=1e-8)):
                raise ValueError("Paper cash or gross-to-net did not reconcile")
            trade_dates = sorted({r["day"] for r in fills})
            pnl_by_day = {str(day): 0. for day in days}
            for row in exits:
                pnl_by_day[row["day"]] += row["net_pnl_inr"]
            results[log_name] = dict(proposed=proposed, fills=len(fills), fill_dates=trade_dates,
                                     rejected=dict(rejected), withheld=proposed-len(fills)-sum(rejected.values()),
                                     gross_inr=gross, costs_inr=fees, net_inr=gross-fees,
                                     peak_drawdown=terminal["max_drawdown"], turnover_inr=terminal["turnover_inr"],
                                     closing_cash=terminal["cash_inr"], unsettled_proceeds=terminal["unsettled_inr"],
                                     largest_entry_inr=max((r["price"]*r["q"]+r["buy_cost_inr"] for r in fills), default=0.),
                                     largest_reserved_stop_risk_inr=max((r["reserved_risk_inr"] for r in fills), default=0.),
                                     observed_fills=0, per_date_net_inr=pnl_by_day)
            all_logs[log_name] = sim.log
            legs[log_name] = dict(buy=sum(r["buy_cost_inr"] for r in fills),
                                  sell=sum(r["sell_cost_inr"] for r in exits), extra_bps=stress*10000)
    return dict(mode="Hypothetical daily-bar simulation under Groww-style current charges; historical tariff and fills unverified.",
                strategies=results, fee_by_leg=legs), all_logs

