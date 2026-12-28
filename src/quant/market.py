"""Observed market evidence, option mathematics, sizing and replay mechanics."""
from datetime import datetime, date
from math import erf, exp, log, sqrt, pi, isfinite
import numpy as np
import pandas as pd


STT_SOURCE='https://www.nseindia.in/static/products-services/equity-derivatives-securities-transaction-tax'


def daily_freshness(last,now):
    from src.operations.calendar import NSEMarketCalendar,IST
    from datetime import timedelta,time
    stamp=pd.Timestamp(now).tz_convert(IST)
    expected=stamp.date()
    if stamp.time()<time(16,0): expected-=timedelta(days=1)
    while not NSEMarketCalendar.is_trading_session(expected): expected-=timedelta(days=1)
    actual=pd.Timestamp(last).tz_convert(IST).date()
    return dict(fresh=actual==expected,expected_session=str(expected),actual_session=str(actual),
                calendar='Bundled NSE calendar; refresh official special-session notices separately')


def charges(entry,exit,quantity,product='delivery',asof=None,brokerage_cap=20.,dp_charge=0.,exchange='NSE'):
    if any(not isfinite(float(v)) or v<=0 for v in (entry,exit,quantity)) or int(quantity)!=quantity: raise ValueError('Positive prices and whole quantity required')
    if product not in ('delivery','intraday','futures','options') or exchange!='NSE': raise ValueError('Unconfigured product/exchange fee schedule')
    asof=date.fromisoformat(str(asof)[:10]) if asof is not None else date.today()
    if asof<date(2024,10,1): raise ValueError('Import a historical fee schedule for dates before October 2024')
    buy,sell=entry*quantity,exit*quantity
    turnover=buy+sell
    brokerage=0. if product=='delivery' else sum(min(brokerage_cap,.0003*v) for v in (buy,sell))
    rates={'delivery':.001,'intraday':.00025,'futures':.0005 if asof>=date(2026,4,1) else .0002,'options':.0015 if asof>=date(2026,4,1) else .001}
    stt=turnover*rates[product] if product=='delivery' else sell*rates[product]
    exchange_fee=turnover*{'delivery':.0000297,'intraday':.0000297,'futures':.0000173,'options':.0003503}[product]
    sebi=turnover*.000001
    stamp=buy*{'delivery':.00015,'intraday':.00003,'futures':.00002,'options':.00003}[product]
    gst=.18*(brokerage+exchange_fee+sebi)
    slippage=turnover*.0005
    parts=dict(brokerage=brokerage,stt=stt,exchange=exchange_fee,sebi=sebi,stamp=stamp,gst=gst,slippage=slippage,dp=dp_charge if product=='delivery' else 0.)
    return dict(parts,total=round(sum(parts.values()),2),asof=asof.isoformat(),stt_source=STT_SOURCE,assumptions='NSE standard turnover fees; configurable discount brokerage and DP; no expiry exercise/assignment or income tax',broker_specific=True)


def regime(frame):
    if len(frame)<200: return dict(state='Unavailable',reason='Needs 200 verified benchmark closes')
    close=np.asarray(frame.close,float)
    ret=np.diff(np.log(close))
    vol=float(np.std(ret[-20:])*sqrt(252)*100)
    avg=float(close[-200:].mean())
    state='Risk-off' if close[-1]<avg else 'Risk-on'
    if vol>30: state='High volatility'
    return dict(state=state,annual_vol_pct=vol,price_vs_200d_pct=float(100*(close[-1]/avg-1)),asof=str(frame.iloc[-1].timestamp),method='Benchmark close vs 200-session mean; 20-session realised volatility')


def sector_rotation(series,benchmark):
    if len(benchmark)<61: return []
    base=benchmark.set_index('timestamp').close
    rows=[]
    for sector,frame in series.items():
        aligned=pd.concat([frame.set_index('timestamp').close,base],axis=1,join='inner').dropna()
        if len(aligned)<61: continue
        a,b=aligned.iloc[:,0],aligned.iloc[:,1]
        rows.append(dict(sector=sector,relative_20d_pct=float(100*((a.iloc[-1]/a.iloc[-21])/(b.iloc[-1]/b.iloc[-21])-1)),relative_60d_pct=float(100*((a.iloc[-1]/a.iloc[-61])/(b.iloc[-1]/b.iloc[-61])-1)),asof=str(aligned.index[-1])))
    return sorted(rows,key=lambda r:r['relative_20d_pct'],reverse=True)


def breakout(frame):
    if len(frame)<25: return dict(state='No setup',reason='Needs 25 complete candles')
    d=frame.iloc[-25:]
    level=float(d.high.iloc[-21:-1].max())
    prior_level=float(d.high.iloc[-22:-2].max())
    last,prev=d.iloc[-1],d.iloc[-2]
    vol_mean=float(d.volume.iloc[-21:-1].mean())
    volume_confirmed=bool(vol_mean>0 and last.volume>=1.5*vol_mean)
    failed=bool(prev.close>prior_level and last.close<prior_level)
    confirmed=bool(last.close>level and volume_confirmed and not failed)
    return dict(state='Failed breakout' if failed else 'Confirmed breakout' if confirmed else 'Waiting for trigger',trigger=level,
                confirmed=confirmed,volume_confirmed=volume_confirmed,invalidation=float(d.low.iloc[-6:-1].min()),
                instruction=f'Wait for a completed candle to close above ₹{level:,.2f} with volume at least 1.5× its prior 20-candle average.',asof=str(last.timestamp))


def multi_timeframe(frame,now):
    df=frame.copy()
    df['timestamp']=pd.to_datetime(df.timestamp,utc=True).dt.tz_convert('Asia/Kolkata')
    stamp=pd.Timestamp(now)
    if stamp.tzinfo is None: raise ValueError('Timezone required')
    df=df[df.timestamp+pd.Timedelta(minutes=5)<=stamp]
    results={}
    for minutes in (15,60):
        bars=[]
        for _,session in df.groupby(df.timestamp.dt.date):
            indexed=session.set_index('timestamp')
            grouped=indexed.resample(f'{minutes}min',origin='start_day',offset='9h15min',label='left',closed='left')
            b=grouped.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
            counts=grouped.close.count()
            b=b[(counts==minutes//5)&(b.index+pd.Timedelta(minutes=minutes)<=stamp)]
            bars.append(b.reset_index())
        results[f'{minutes}m']=breakout(pd.concat(bars,ignore_index=True)) if bars else dict(state='No setup')
    results['agreement']=all(results[k].get('confirmed',False) for k in ('15m','60m'))
    return results


def anomalies(frame):
    if len(frame)<61: return dict(available=False,reason='Needs 61 sessions')
    r=frame.close.pct_change()*100
    past=r.iloc[-61:-1]
    med=float(past.median());mad=float((past-med).abs().median())
    score=abs(float(r.iloc[-1])-med)/(1.4826*mad) if mad>0 else None
    volume=float(frame.volume.iloc[-1]/frame.volume.iloc[-61:-1].median()) if frame.volume.iloc[-61:-1].median()>0 else None
    return dict(available=True,robust_return_z=score,volume_multiple=volume,flag=bool(score is not None and score>4),method='Prior 60 sessions only; robust median absolute deviation')


def institutional(delivery,deals,flows):
    evidence=[]
    delivery=list({r['asof']:r for r in delivery}.values())
    flows=list({r['asof']:r for r in flows}.values())
    if delivery:
        payloads=[r['payload'] for r in delivery]
        recent=payloads[-1]
        if len(payloads)>=21:
            reference=np.mean([p['delivery_pct'] for p in payloads[-21:-1]])
            evidence.append(dict(type='Delivery',value=recent['delivery_pct'],above_20d_pp=recent['delivery_pct']-reference,asof=delivery[-1]['asof'],source=delivery[-1]['source']))
        else: evidence.append(dict(type='Delivery',value=recent['delivery_pct'],note='Insufficient prior delivery history',asof=delivery[-1]['asof'],source=delivery[-1]['source']))
    for r in deals[-20:]: evidence.append(dict(type=r['kind'],**r['payload'],source=r['source'],asof=r['asof']))
    return dict(stock_evidence=evidence,market_flows=[dict(r['payload'],asof=r['asof'],source=r['source']) for r in flows[-5:]],
                interpretation='Delivery indicates holding activity, not institutional identity. Bulk/block disclosures identify participants only as reported. FII/DII aggregates are market-wide and provisional.',
                signal='Evidence available; accumulation unconfirmed' if evidence else 'Unavailable',missing=[s for s,v in [('delivery',delivery),('bulk/block deals',deals),('FII/DII aggregate',flows)] if not v])


def bs(spot,strike,years,rate,iv,right='CE',dividend=0.):
    if right not in ('CE','PE') or any(not isfinite(float(v)) for v in (spot,strike,years,rate,iv,dividend)) or min(spot,strike,years,iv)<=0: raise ValueError('Invalid Black-Scholes inputs')
    n=lambda x:.5*(1+erf(x/sqrt(2)))
    density=lambda x:exp(-x*x/2)/sqrt(2*pi)
    d1=(log(spot/strike)+(rate-dividend+.5*iv*iv)*years)/(iv*sqrt(years));d2=d1-iv*sqrt(years)
    s=spot*exp(-dividend*years);k=strike*exp(-rate*years)
    call=s*n(d1)-k*n(d2)
    price=call if right=='CE' else call-s+k
    delta=exp(-dividend*years)*(n(d1) if right=='CE' else n(d1)-1)
    gamma=exp(-dividend*years)*density(d1)/(spot*iv*sqrt(years))
    vega=s*density(d1)*sqrt(years)/100
    theta=(-s*density(d1)*iv/(2*sqrt(years))-rate*k*n(d2)+dividend*s*n(d1)) if right=='CE' else (-s*density(d1)*iv/(2*sqrt(years))+rate*k*n(-d2)-dividend*s*n(-d1))
    return dict(price=price,delta=delta,gamma=gamma,vega_per_iv_point=vega,theta_per_day=theta/365,assumptions='European Black-Scholes; constant rates/dividends, calendar-year time; model values are not market quotes')


def implied_vol(premium,spot,strike,years,rate,right='CE',dividend=0.):
    low,high=.0001,5.
    if not isfinite(premium) or premium<=0: return None
    if premium<bs(spot,strike,years,rate,low,right,dividend)['price'] or premium>bs(spot,strike,years,rate,high,right,dividend)['price']: return None
    for _ in range(80):
        mid=(low+high)/2
        if bs(spot,strike,years,rate,mid,right,dividend)['price']>premium: high=mid
        else: low=mid
    return (low+high)/2


def option_chain(rows):
    if not rows: return dict(available=False,reason='No sourced option-chain snapshot')
    ce=pe=0
    for r in rows:
        if r['right'] not in ('CE','PE') or r['oi']<0 or r['lot_size']<=0 or int(r['lot_size'])!=r['lot_size']: raise ValueError('Invalid option contract/OI')
        if r['right']=='CE': ce+=r['oi']
        else: pe+=r['oi']
    return dict(available=True,call_oi=ce,put_oi=pe,pcr=pe/ce if ce else None,contracts=len(rows),interpretation='OI is outstanding positions, not a directional probability')


def payoff(legs,spots):
    values=np.zeros(len(spots),float)
    for leg in legs:
        if leg['right'] not in ('CE','PE') or leg['side'] not in ('BUY','SELL') or leg['lots']<1 or int(leg['lots'])!=leg['lots'] or leg['lot_size']<1 or leg['premium']<0: raise ValueError('Invalid option leg')
        intrinsic=np.maximum(0,np.asarray(spots)-leg['strike']) if leg['right']=='CE' else np.maximum(0,leg['strike']-np.asarray(spots))
        values+=(intrinsic-leg['premium'])*leg['lots']*leg['lot_size']*(1 if leg['side']=='BUY' else -1)
    return values


def plan(frame,capital=100000,risk_pct=1,lot_size=1):
    if len(frame)<25: return dict(available=False,reason='No setup: insufficient candles')
    setup=breakout(frame)
    entry=setup['trigger']*1.001;stop=setup['invalidation']
    if entry<=stop or capital<=0 or not 0<risk_pct<=2 or lot_size<1: return dict(available=False,reason='No setup: invalid risk bounds')
    target=entry+2*(entry-stop)
    risk_budget=capital*risk_pct/100
    quantity=int(min(risk_budget/(entry-stop),capital/entry)//lot_size)*lot_size
    # Reserve fees and slippage inside both cash and risk budgets.
    while quantity>0:
        fees=charges(entry,target,quantity)
        loss_fees=charges(entry,stop,quantity)['total']
        if entry*quantity+fees['total']<=capital and (entry-stop)*quantity+loss_fees<=risk_budget: break
        quantity-=lot_size
    if quantity<=0: return dict(available=False,reason='No setup: risk/capital cannot cover one lot plus charges')
    return dict(available=True,entry_zone=[entry,entry*1.002],stop=stop,target=target,quantity=quantity,risk_reward=2.,costs=fees,net_target_pnl=(target-entry)*quantity-fees['total'],
                instruction=f'Wait for a daily candle to close above ₹{setup["trigger"]:,.2f} with confirmed volume; consider the next session open only.',
                cancels=f'Cancel below ₹{stop:,.2f}, on a failed breakout, stale data, or an open above the entry zone.',confirmed=setup['confirmed'],timeframe='1 day',asof=setup['asof'])
