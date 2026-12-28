"""Pre-registered research screens, independent critique and paired diagnostics."""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd

from .direction_metrics import block_interval
from .p8_memory import canonical,instant,number


@dataclass(frozen=True)
class Setup:
    name: str
    formula: str
    inputs: tuple
    predicate: object
    target: str
    dataset: str='daily'


SETUPS=(
    Setup('delivery_expansion','Delivery share ≥ 1.5× its prior 20-session median',('delivery_share','delivery_median20'),lambda a,b:b>0 and a>=1.5*b,'market_relative_1','official delivery'),
    Setup('breakout_volume','Close > prior 20-session high and volume ≥ 1.5× ADV20',('close','prior_high20','rvol20'),lambda c,h,v:c>h and v>=1.5,'breakout_1'),
    Setup('sector_rotation','Sector return ≥ 2 pp above Nifty over five sessions',('sector_ret5','market_ret5'),lambda s,m:s-m>=2,'sector_relative_1'),
    Setup('defensive_strength','Nifty down ≥ 0.5% today while stock returned ≥ 1%',('market_ret1','ret1'),lambda m,r:m<=-.5 and r>=1,'market_relative_1'),
    Setup('volatility_transition','Volatility ratio ≤ 0.7 with current relative volume ≥ 1.5',('vol_ratio','rvol20'),lambda v,r:v<=.7 and r>=1.5,'vol_expansion_1'),
    Setup('verified_event','At least one independently published matched event before the cutoff',('verified_event_count',),lambda c:c>=1,'market_relative_1','verified events'),
    Setup('gap_continuation','Verified regular-session gap ≥ 1% and completed opening range advances',('observed_gap_pct','opening_range_return_pct'),lambda g,r:g>=1 and r>0,'open_1','intraday'),
    Setup('gap_reversal','Verified regular-session gap ≤ −1% and completed opening range advances',('observed_gap_pct','opening_range_return_pct'),lambda g,r:g<=-1 and r>0,'open_1','intraday'),
    Setup('momentum','Five-session return ≥ 3% and 20-session return ≥ 5%',('ret5','ret20'),lambda a,b:a>=3 and b>=5,'close_1'),
    Setup('mean_reversion','RSI14 ≤ 30 with five-session return ≤ −3%',('rsi14','ret5'),lambda r,m:r<=30 and m<=-3,'close_1'),
    Setup('institutional_disclosure','At least one verified disclosure matched to this stock before cutoff',('verified_deals',),lambda n:n>0,'profit_1','verified institutional'),
    Setup('breadth_divergence','Nifty ≥ +0.5% while less than 40% of stocks advance',('market_ret1','breadth_advancers'),lambda m,b:m>=.5 and b<.4,'market_direction_1'),
    Setup('timeframe_agreement','Five-, 20- and 60-session trends positive',('ret5','ret20','ret60'),lambda a,b,c:min(a,b,c)>0,'close_1'),
)


def setups(features):
    result={}
    for rule in SETUPS:
        values=[number(features.get(field)) for field in rule.inputs]
        missing=[field for field,x in zip(rule.inputs,values) if x is None]
        result[rule.name]=dict(formula=rule.formula,target=rule.target,dataset=rule.dataset,missing=missing,
                              triggered=None if missing else bool(rule.predicate(*values)))
    return result


def statistical_risks(features):
    """Risk indicators from observed prices and volumes. Never infer manipulation."""
    v,a,r=[number(features.get(k)) for k in ('rvol20','average_volume','ret1')]
    return dict(volume_price_anomaly=abs(r)>=5 and v>=3 if v is not None and r is not None else None,
                thin_activity=a<25000 if a is not None else None,
                failed_breakout=_failed_breakout(features),
                verified_spread=number(features.get('verified_spread_bps')),
                interpretation='Statistical warnings from observed measurements')


def specialist_evidence(features):
    """Expose separate evidence and target definitions without inventing a fitted output."""
    mapped={
        'market_direction':('market_ret1','market_ret5','breadth_advancers','market_vol20'),
        'sector_direction':('sector_ret5','sector_ret20','sector_relative5'),
        'stock_residual':('market_relative5','sector_relative5','rvol20','ret5'),
        'event_reaction':('verified_event_count',),
        'institutional_and_liquidity':('verified_deals','delivery_share','average_volume','liquidity_change'),
        'breakout_and_volatility':('prior_high20','close','vol_ratio','rvol20'),
        'executable_profit':('known_cost_floor','known_quantity','volatility','average_volume'),
    }
    return {role:dict(available=[name for name in names if number(features.get(name)) is not None],
                      missing=[name for name in names if number(features.get(name)) is None],
                      evidence={name:number(features.get(name)) for name in names},
                      prediction=None,research_only=True)
            for role,names in mapped.items()}


def _failed_breakout(f):
    h,trigger,c=[number(f.get(k)) for k in ('high','prior_high20','close')]
    return h>trigger and c<=trigger if None not in (h,trigger,c) else None


@dataclass(frozen=True)
class ReturnRange:
    mean: float | None=None
    median: float | None=None
    low: float | None=None
    high: float | None=None
    expected_volatility: float | None=None
    p_exceed_cost: float | None=None
    p_target_before_stop: float | None=None
    interval_source: str | None=None

    def __post_init__(self):
        vals=(self.mean,self.median,self.low,self.high,self.expected_volatility,self.p_exceed_cost,self.p_target_before_stop)
        if any(v is not None and not math.isfinite(v) for v in vals):raise ValueError('Non-finite distribution')
        if ((self.low is None)!=(self.high is None) or
            self.low is not None and (not self.interval_source or self.low>self.high or
                self.median is not None and not self.low<=self.median<=self.high)):
            raise ValueError('Invalid interval, order or lineage')
        if ((self.expected_volatility is not None and self.expected_volatility<0) or
            any(v is not None and not 0<=v<=1 for v in (self.p_exceed_cost,self.p_target_before_stop))):
            raise ValueError('Invalid volatility or event probability')


def interval_diagnostics(ranges,truth):
    pairs=[(r,y) for r,y in zip(ranges,truth,strict=True) if r.low is not None and number(y) is not None]
    if not pairs:return dict(count=0,observed_coverage=None,mean_width=None)
    return dict(count=len(pairs),observed_coverage=sum(r.low<=y<=r.high for r,y in pairs)/len(pairs),
                mean_width=sum(r.high-r.low for r,_ in pairs)/len(pairs))


def critique(scenario,as_of,*,peer_probabilities=(),comparables=None,stale_sources=(),ood=None,setup_evidence=None):
    timestamp=instant(as_of)
    features=scenario['features']
    p=number(scenario.get('probability'))
    mean=number(scenario.get('expected_return_pct'))
    cost=number(features.get('known_cost_floor'))
    support=[];contradictions=[];reasons=['Independent specialist validation gate is closed']
    cutoff=instant(scenario['cutoff_at']);created=instant(scenario['known_at'])
    if not created<=timestamp<=cutoff:reasons.append('Outside the recorded information window')
    if p is None or not 0<=p<=1:reasons.append('Direction probability unavailable or invalid')
    if mean is None or cost is None:reasons.append('Net return or execution costs unavailable')
    elif mean<=cost:contradictions.append('Expected price move falls below known cost floor')
    else:support.append('Frozen point estimate exceeds the modelled cost floor')
    if stale_sources:reasons.append('Stale sources: '+', '.join(sorted(set(stale_sources))))
    if scenario.get('benchmark_window_calendar_complete') is not True:reasons.append('Benchmark session completeness unverified')
    sector=number(features.get('sector_ret5'));momentum=number(features.get('ret5'))
    if p is not None and p>.5 and sector is not None and sector<0:contradictions.append('Sector momentum opposes raw UP call')
    if p is not None and p<.5 and momentum is not None and momentum>0:contradictions.append('Recent stock momentum opposes raw NOT-UP call')
    peers=[float(x) for x in peer_probabilities if number(x) is not None and 0<=float(x)<=1]
    if len(peers)>1 and min(peers)<.5<max(peers):contradictions.append('Frozen specialists disagree on sign')
    if number(features.get('hmm_high_vol')) is not None and features['hmm_high_vol']>=.99:
        contradictions.append('Shared HMM is saturated; its probability is uncalibrated for stock direction')
    if number(features.get('volatility')) is None:reasons.append('Volatility unavailable')
    elif features['volatility']>=.05:contradictions.append('High observed daily volatility')
    if ood is True:reasons.append('Frozen OOD diagnostic fired')
    if ood is None:reasons.append('Frozen OOD diagnostic unavailable')
    if not comparables or comparables['comparables']<20:reasons.append('Too few independently observed comparable situations')
    elif comparables.get('mean_independent_after_cost_event_pct',0) is not None and comparables['mean_independent_after_cost_event_pct']<=0:
        contradictions.append('Comparable historical after-cost events had non-positive mean')
    if setup_evidence:
        support.extend(f"Research pattern observed: {name}" for name,row in setup_evidence.items() if row['triggered'] is True)
    return dict(decision='NO TRADE',qualifies=False,raw_probability=p,probability_modified=False,
                supporting=support,contradictory=contradictions,rejection_reasons=reasons)


def proposals(frequencies,eligibility,previous=None):
    """Prioritise coverage, material inputs, and test cost before looking at realised performance."""
    previous=previous or {}
    results=[]
    for rule in SETUPS:
        f=frequencies.get(rule.name,{})
        coverage=f.get('coverage',0.)
        reliable=.9 if rule.dataset=='daily' else .65 if coverage else 0.
        cost=1 if rule.dataset=='daily' else 3
        independent=0 if rule.name in previous else 1
        priority=round(4*coverage+2*reliable+independent+1/cost,4)
        config=dict(id='p8-v1-'+rule.name,target=rule.target,rule=rule.formula,
                    predictors=list(rule.inputs),information_cutoff='Recorded availability before executable 09:15 IST, cutoff 09:00; intraday uses next complete bar',
                    periods=dict(training='earliest eligible historical block',calibration='later disjoint block',
                        validation='later disjoint chronological block',independent='future untouched dates only'),
                    embargo='Purge overlapping labels and impose at least the maximum horizon of session embargo',
                    baselines=['market-only','price-volume','momentum','always-NOT-UP','no-trade'],
                    minimum=dict(dates=120,matured_outcomes=3000,coverage=.1),
                    acceptance='Paired date-level Brier gain and after-cost expectancy with positive lower bounds; Holm correction across family hypotheses',
                    rejection='Insufficient PIT data, coverage, independent evidence or achievable after-cost edge',
                    cost='NSE cash, Groww brokerage and statutory charges, modelled execution friction',
                    priority=priority,prior_rejection=previous.get(rule.name),status='deferred' if independent else 'prior_trial_rejected',
                    eligibility=eligibility,training=False,production_promotion=False)
        config['sha256']=sha256(canonical(config).encode()).hexdigest()
        results.append(config)
    return sorted(results,key=lambda obj:(-obj['priority'],obj['id']))


def opportunity_groups(rows, universe=None):
    """Rank original opportunities first, then check realised outcome coverage."""
    rng=np.random.default_rng(20261203)
    order=('cost_adjusted_point','momentum','relative_strength')
    labels={s['record_id']:y for s,y in rows}
    universe=universe if universe is not None else [s for s,_ in rows]
    groups={}
    observed_dates={s['day'] for s,_ in rows}
    for s in universe:
        if (s['day'] in observed_dates and number(s.get('expected_return_pct')) is not None and
                all(number(s['features'].get(k)) is not None for k in ('ret5','market_relative5','known_cost_floor'))):
            groups.setdefault(s['day'],[]).append(s)
    def net(s):
        return labels.get(s['record_id'],{}).get('event_net_pct')
    result={}
    for day,items in sorted(groups.items()):
        ranked={
            'cost_adjusted_point': sorted(items,key=lambda r:(-(r['expected_return_pct']-r['features']['known_cost_floor']),r['instrument'])),
            'momentum': sorted(items,key=lambda r:(-r['features']['ret5'],r['instrument'])),
            'relative_strength': sorted(items,key=lambda r:(-r['features']['market_relative5'],r['instrument'])),
        }
        actual=[net(s) for s in items]
        observed=sum(v is not None for v in actual)
        daily={}
        for size in (5,10,20,50):
            if len(items)<size:continue
            group={'no_trade':0.}
            for name in order:
                selected=[net(s) for s in ranked[name][:size]]
                group[name]=float(np.mean(selected)) if all(v is not None for v in selected) else None
                group[name+'_resolved']=sum(v is not None for v in selected)
            if observed==len(items):
                data=np.array(actual)
                random=[float(data[rng.choice(len(items),size,replace=False)].mean()) for _ in range(200)]
                group.update(random_mean=float(np.mean(random)),random_p05=float(np.percentile(random,5)),random_p95=float(np.percentile(random,95)))
            else:group.update(random_mean=None,random_p05=None,random_p95=None)
            daily[str(size)]=group
        result[day]=dict(rows=len(items),resolved=observed,groups=daily)
    return dict(input_rows=len(rows),complete_cost_paired_rows=sum(x['resolved'] for x in result.values()),independent_dates=len(result),
                comparisons=result,interpretation='Independent long-event returns, separate from the shared-cash simulator')


def selective(rows):
    rows=[(s,y) for s,y in rows if number(s.get('probability')) is not None]
    output={}
    for desired in (.6,.7,.8,.9):
        selected=[(s,y) for s,y in rows if max(s['probability'],1-s['probability'])>=desired]
        dates={}
        for s,y in selected:
            dates.setdefault(s['day'],[]).append(((s['probability']>=.5)==bool(y['direction']),
                                                  y.get('event_net_pct') if s['probability']>=.5 else 0))
        coverage=len(selected)/len(rows) if rows else 0.
        means=[float(np.mean([a for a,_ in values])) for _,values in sorted(dates.items())]
        interval=block_interval(means) if means else dict(independent_dates=0,lower=None,upper=None,reason='No selected evidence')
        net=[r for values in dates.values() for _,r in values if r is not None]
        output[str(desired)]=dict(rows=len(selected),coverage=coverage,independent_dates=len(means),interval=interval,
            accuracy=float(np.mean(means)) if means else None,mean_event_net_pct=float(np.mean(net)) if net else None,
            minimum_coverage=.1,qualification=False,reason='Predeclared descriptive bins; qualification requires independent paired evidence and a reviewed protocol')
    return output


def hindsight(rows):
    events=[]
    for s,y in rows:
        if y.get('event_net_pct') is None:continue
        p=s['probability'];actual=bool(y['direction']);correct=(p>=.5)==actual
        cf=max(p,1-p)
        tags=['rejected_correct' if correct else 'rejected_incorrect'] if not s['qualified'] else []
        if not s['qualified'] and y['event_net_pct']>0:tags.append('positive_event_in_hindsight')
        if not correct and cf>=.6:tags.append('high_confidence_error')
        if correct and cf<=.52:tags.append('low_confidence_correct')
        if p>=.5 and not actual:tags.append('always_not_up_beats_model')
        events.append(dict(prediction_id=s['record_id'],day=s['day'],tags=tags,event_net_pct=y['event_net_pct'],
                           observed_at=y['observed_at'],hindsight=True))
    return events


def fingerprint(archive,instrument,as_of,lookback=252):
    """Measure a point-in-time profile from two same-cutoff immutable price vintages."""
    if not 40<=lookback<=500:raise ValueError('Fingerprint lookback outside review bounds')
    cutoff=pd.Timestamp(instant(as_of))
    s,sv=archive.load(instrument,known_at=cutoff)
    m,mv=archive.load('NSE:NIFTY50',known_at=cutoff)
    if not sv or not mv:return dict(status='unavailable',reason='No visible stock or benchmark vintage')
    def frame(data):
        stamp=pd.to_datetime(data.timestamp,utc=True)
        local=stamp.dt.tz_convert('Asia/Kolkata')
        close_clock=local.dt.normalize()+pd.Timedelta(hours=16)
        visible=data.loc[close_clock<=cutoff].assign(day=local.dt.date)
        if visible.day.duplicated().any():raise ValueError('Duplicate archived session')
        return visible.set_index('day').sort_index().tail(lookback+1)
    s,m=frame(s),frame(m)
    x=s[['close']].join(m[['close']].rename(columns={'close':'nifty'}),how='inner')
    r=x.pct_change(fill_method=None).dropna()
    if len(r)<40:return dict(status='unavailable',paired_sessions=len(r),reason='Insufficient aligned recent candles')
    beta=r.close.cov(r.nifty)/r.nifty.var() if r.nifty.var()>0 else None
    peaks=x.close.cummax()
    stress=r.loc[r.nifty<=-.01,'close']
    gaps=(s.open/s.close.shift()-1).dropna()
    last=float(s.close.iloc[-1])
    timeline={f'return_{h}_pct':100*(last/float(s.close.iloc[-h-1])-1) if len(s)>h else None for h in (5,21,63)}
    previous=s.iloc[:-1].tail(20)
    return dict(status='descriptive',instrument=instrument,paired_sessions=len(r),as_of=str(cutoff),session=str(x.index[-1]),
                beta=number(beta),annualised_volatility=number(r.close.std()*np.sqrt(252)),
                return_autocorrelation_1=number(r.close.autocorr(lag=1)),max_drawdown=number((x.close/peaks-1).min()),
                median_turnover_inr=number((s.close*s.volume).median()),gap_std=number(gaps.std()),
                large_gap_fraction=number((gaps.abs()>=.015).mean()),stress_days=len(stress),stress_mean=number(stress.mean()),
                timeframe_returns=timeline,resistance20=number(previous.high.max()),support20=number(previous.low.min()),
                range20_fraction=number((previous.high.max()-previous.low.min())/last),
                sector_sensitivity=None,delivery_profile=None,event_reaction_profile=None,
                stock_version=sv['id'],stock_sha256=sv['sha256'],market_version=mv['id'],market_sha256=mv['sha256'],
                historical_adjustments_verified=False,interpretation='Paired archived closes. Historical membership and adjustment coverage are incomplete.')
