"""New feature calculations and fixed zero-fit tests on two archived eras."""
import os
import sys
from datetime import date
from pathlib import Path

from acquire_delivery import APP, HERE, LAB, P11, put, read

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[key]='2'
sys.path[:0]=[str(APP),str(P11)]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.intelligence.phase10_stock import IDENTITY, percentile
from src.intelligence.v2_stock_features import Panel, divide, signal_scores
from phase11_panel import digest, horizon_labels, verify
from phase11_metrics import interval, number
from phase11_portfolio import ArchiveCalendar, order
from src.intelligence.p8_portfolio import Bar, Replay

FIELDS=['delivery_level','delivery_rise','delivery_divergence']
PROFILE=['negative_volatility20','value20','beta20','residual_volatility20','trend_persistence',
         'mean_reversion_response','negative_gap_sensitivity','volume_response','delivery_level',
         'delivery_rise','downside_volatility','drawdown20','recovery20','falling_market_mean']


def lagged_corr(x,y):
    dx=x-x.mean(axis=0)
    dy=y-y.mean(axis=0)
    return divide((dx*dy).sum(axis=0),np.sqrt((dx**2).sum(axis=0)*(dy**2).sum(axis=0)))


def extras(panel, high, low, delivery, origin, columns):
    prev=slice(origin-20,origin)
    trailing=slice(origin-29,origin+1)
    c=panel.c[origin,columns]
    h=high[origin,columns]
    l=low[origin,columns]
    closes=panel.c[trailing,columns]
    old_peak=high[prev,columns].max(axis=0)
    moves=panel.ret[trailing,columns]
    intraday=panel.intraday[trailing,columns]
    intra_prior=panel.c[origin-30:origin,columns]
    gap=divide(panel.o[trailing,columns],intra_prior)-1
    volumes=panel.v[trailing,columns]
    ds=delivery[origin-5:origin+1,columns]
    rise=ds[-1]-np.mean(ds[:-1],axis=0)
    falling=panel.market[trailing]<0
    return dict(distance_ma30=divide(c,closes.mean(axis=0))-1,
                breakout=divide(c,old_peak)-1,
                failed_breakout=-np.maximum(divide(h,old_peak)-1,0)*(c<old_peak),
                close_strength=divide(c-l,h-l),
                negative_gap_sensitivity=-abs(lagged_corr(gap,intraday)),
                trend_persistence=(moves>0).mean(axis=0),
                mean_reversion_response=-lagged_corr(moves[:-1],moves[1:]),
                volume_response=lagged_corr(np.diff(np.log(volumes),axis=0),moves[1:]),
                downside_volatility=np.sqrt(np.mean(np.minimum(moves,0)**2,axis=0)),
                value20=np.mean(closes[-20:]*volumes[-20:],axis=0),
                falling_market_mean=moves[falling].mean(axis=0) if falling.sum()>=5 else np.full(len(columns),np.nan),
                delivery_level=ds[-1],delivery_rise=rise,delivery_divergence=-rise*moves[-1])


def make_panel(year,start,end,delivery,hs):
    record=read(P11/f'PHASE11_ARCHIVE_RECEIPT_{year}.json')
    dates=read(P11/f'NSE_ARCHIVE_SLATE_{year}.json')['regular']
    first={'2020':'2020-03-02','2021':'2021-04-01'}[year]
    end_index=dates.index(end)
    last=dates[end_index+max(hs)]
    dates=[x for x in dates if first<=x<=last]
    bars=pd.read_parquet(verify(record['path'],record['sha256']),filters=[('day','>=',first),('day','<=',last)])
    bars=bars[bars['isin'].str.startswith('INE')].copy()
    p=Panel(bars,dates)
    d=bars[['day',*IDENTITY]].merge(delivery[['day','symbol','isin','delivery_share']],how='left',
                                    on=['day','symbol','isin'],validate='one_to_one')
    def mat(frame,col):
        return frame.pivot(index='day',columns=IDENTITY,values=col).reindex(index=dates,columns=p.keys).to_numpy(float)
    high,low,delivered=mat(bars,'high'),mat(bars,'low'),mat(d,'delivery_share')
    output=[]
    breadth=[]
    for i,session in enumerate(dates):
        if session<start or session>end:
            continue
        f,columns,universe=p.features(i)
        trend,vol=p.regime(i)
        f=f.assign(session=session,slot=i,trend=trend,market_volatility=vol,active_equities=universe)
        if f.empty:
            breadth.append(dict(session=session,eligible=0,active=universe))
            continue
        current=extras(p,high,low,delivered,i,columns)
        for name,values in current.items():
            f[name]=values
        f['momentum_risk']=f.momentum20/(-f.negative_volatility20).clip(lower=.002)
        f['compression']=-f.vol_expansion
        f['negative_volume_sensitivity']=-f.vol_price_corr20.abs()
        base=signal_scores(f,session,np.prod(1+p.market[i-4:i+1])-1)
        f['lowvol_liquidity']=base.low_vol_liquidity
        blend_parts=['momentum_risk','compression','failed_breakout','close_strength','negative_gap_sensitivity']
        f['price_behavior_fixed']=np.nan
        usable=f[blend_parts].dropna()
        if len(usable)>=2:
            f.loc[usable.index,'price_behavior_fixed']=usable.apply(percentile).mean(axis=1)
        f['entry_day']=dates[i+1]
        f['entry_o']=p.o[i+1,columns]
        f['entry_c']=p.c[i+1,columns]
        f['entry_h']=high[i+1,columns]
        f['entry_l']=low[i+1,columns]
        f['entry_volume']=p.v[i+1,columns]
        f['entry_previous']=p.previous[i+1,columns]
        f['entry_basis']=p.boundary[i+1,columns]
        f['adv20']=p.v[i-19:i+1,columns].mean(axis=0)
        for h in hs:
            actual,mfe,mae=horizon_labels(p,high,low,i,columns,h)
            f[f'actual_{h}']=actual
            f[f'mfe_{h}']=mfe
            f[f'mae_{h}']=mae
        actual=p.ret[i,columns]
        history=high[i-19:i+1,columns]
        lows=low[i-19:i+1,columns]
        trailing_value=f.value20.sort_values()
        breadth.append(dict(session=session,active=universe,eligible=len(f),advance=float((actual>0).mean()),
                            decline=float((actual<0).mean()),above_ma30=float(f.distance_ma30.gt(0).mean()),
                            breakout_highs=float((history[-1]>=history.max(axis=0)).mean()),
                            breakout_lows=float((lows[-1]<=lows.min(axis=0)).mean()),
                            return_dispersion=float(np.std(actual)),market_sample_vol=number(float(np.std(p.market[i-19:i+1]))),
                            liquidity_top_decile=float(trailing_value.tail(max(1,len(f)//10)).sum()/trailing_value.sum())))
        output.append(f.reset_index())
    return pd.concat(output,ignore_index=True),breadth,dates,record['sha256']


def evaluate_one(piece,factor,h):
    target=f'actual_{h}'
    g=piece.dropna(subset=[factor,'lowvol_liquidity']).copy()
    if len(g)<100:
        return None
    g['factor_score']=percentile(g[factor])
    g['base_score']=percentile(g.lowvol_liquidity)
    g['blend']=(g.factor_score+g.base_score)/2
    y=g.dropna(subset=[target])
    if len(y)<100 or y[target].nunique()<2:
        return None
    actual=y[target]
    order=g.sort_values('factor_score',kind='stable',ascending=False)
    top,bottom=order.head(20)[target],order.tail(20)[target]
    direction=actual.gt(0)
    ic=y.factor_score.corr(actual,method='spearman')
    base_ic=y.base_score.corr(actual,method='spearman')
    blend_ic=y.blend.corr(actual,method='spearman')
    return dict(eligible=len(piece),feature_rows=len(g),paired=len(y),ic=ic,base_ic=base_ic,blend_ic=blend_ic,
                lift=blend_ic-base_ic,positive_ic=float(ic>0) if np.isfinite(ic) else np.nan,
                auc=roc_auc_score(direction,y.factor_score) if direction.nunique()==2 else np.nan,
                top20=top.mean(),spread=top.mean()-bottom.mean(),
                factor_baseline_corr=y.factor_score.corr(y.base_score,method='spearman'))


def summary(frame,era,factors,horizons,dates,start,end):
    wanted=[d for d in dates if start<=d<=end]
    rows=[]
    for factor in factors:
        coverage=frame[factor].notna().mean()
        for h in horizons:
            details=[]
            for date_key,g in frame.groupby('session',sort=True):
                v=evaluate_one(g,factor,h)
                if v:
                    details.append(dict(session=date_key,trend=g.trend.iloc[0],**v))
            if not details:
                rows.append(dict(era=era,factor=factor,horizon=h,origins=0,coverage=coverage,scheduled_origins=len(wanted)))
                continue
            daily=pd.DataFrame(details).set_index('session')
            block=max(5,h)
            bounds=interval(daily.lift.reindex(wanted),block)
            avg=daily.select_dtypes('number').mean().to_dict()
            trend=daily.groupby('trend').lift.mean()
            rows.append(dict(era=era,factor=factor,horizon=h,origins=len(daily),coverage=coverage,
                             scheduled_origins=len(wanted),matched_stock_dates=int(daily.paired.sum()),
                             paired_coverage=float(daily.paired.sum()/len(frame)),block_length=block,
                             nonoverlap_origins=sum(d in daily.index for d in wanted[::h]),
                             lift_ci_low=bounds[0],lift_ci_high=bounds[1],**avg,
                             bull_lift=trend.get('bull'),bear_lift=trend.get('bear'),sideways_lift=trend.get('sideways')))
    return rows


def replay(frame,dates,start,end,choice):
    cal=ArchiveCalendar(dates)
    runner=Replay(1000,cal)
    proposed=0
    eligible=0
    for idx,session in enumerate(dates):
        if session<start or session>end:
            continue
        g=frame[frame.session.eq(session)]
        selected=g.head(0)
        if choice=='factor':
            selected=g.nlargest(3,'lowvol_liquidity',keep='first')
        elif choice=='fixed_price_blend':
            present=g.dropna(subset=['price_behavior_fixed']).copy()
            if len(present)>=2:
                present['ranked']=(percentile(present.lowvol_liquidity)+percentile(present.price_behavior_fixed))/2
                selected=present.nlargest(3,'ranked',keep='first')
        instructions=[]
        bars={}
        for row in selected.itertuples(index=False):
            instruction=order(row,date.fromisoformat(session))
            proposed+=1
            eligible+=runner._size(row.origin_close,instruction,200,10)>0
            instructions.append(instruction)
            liquid=np.isfinite(row.entry_o) and row.entry_o>0 and row.entry_volume>=400/row.entry_o
            bars[instruction.instrument]=Bar(row.entry_previous,row.entry_o,row.entry_h,row.entry_l,row.entry_c,
                                             row.entry_volume,bool(liquid),True,bool(row.entry_basis))
        runner.step(date.fromisoformat(dates[idx+1]),bars,instructions)
    state=runner.snapshot()
    return dict(policy=choice,proposed=proposed,planning_affordable=eligible,
                executed=sum(x['status']=='BUY' for x in state['log']),net_pnl_inr=state['realised_pnl_inr'],
                charges_inr=state['charges_inr'],turnover_inr=state['turnover_inr'],max_drawdown=state['max_drawdown'],
                unresolved=state['unresolved'],actual_paper_orders=0)


def main(job):
    design=read(HERE/'DESIGN.json')
    receipt=read(HERE/'DELIVERY_ACQUISITION.json')
    assert receipt['complete']
    if 'panel' in receipt:
        source=receipt['panel']
        delivery=pd.read_parquet(verify(source['path'],source['sha256']))
    else:
        delivery=pd.DataFrame(columns=['day','symbol','isin','delivery_share'])
    factors=list(design['factors'])
    output=[]
    runs=[]
    profiles=[]
    breadth=[]
    panels=[]
    for era,year in zip(('development','replication'),design['archives']):
        start,end=design[era]
        frame,market,dates,checksum=make_panel(year,start,end,delivery,design['horizons'])
        daily=summary(frame,era,factors,design['horizons'],dates,start,end)
        output.extend(daily)
        for option in ('factor','fixed_price_blend','no_trade'):
            runs.append(dict(era=era,**replay(frame,dates,start,end,option)))
        profiles.append(frame[['session','isin','symbol',*PROFILE]].assign(era=era))
        breadth.extend(dict(era=era,**item) for item in market)
        panels.append(frame.assign(era=era,parent_archive_sha256=checksum,strict_point_in_time=False))
    stats=pd.DataFrame(output)
    classification={}
    for name,g in stats[stats.horizon.eq(1)].groupby('factor'):
        if (g.origins==0).all():
            state='unavailable'
        elif (g.origins<20).any() or (g.paired_coverage<.80).any():
            state='insufficient coverage'
        elif (g.lift>=.01).all() and (g.lift_ci_low>0).all():
            state='promising'
        elif (g.factor_baseline_corr.abs()>=.80).all():
            state='redundant'
        else:
            state='unstable or failed increment'
        classification[name]=state
    stats['classification']=stats.factor.map(classification)
    stats.to_csv(HERE/'FEATURE_INTELLIGENCE_RESULTS.csv',index=False)
    for name,table in [('feature_and_targets',pd.concat(panels,ignore_index=True)),
                       ('stock_profiles',pd.concat(profiles,ignore_index=True)),
                       ('market_breadth',pd.DataFrame(breadth))]:
        table.to_parquet(LAB/(name+'.parquet'),index=False,compression='zstd')
    put(HERE/'STUDY_RECEIPT.json',dict(design_sha256=digest(HERE/'DESIGN.json'),fit_attempts=0,
        classifications=classification,rows=len(stats),portfolio=runs,job=job.status(),
        files={n:dict(path=str(LAB/(n+'.parquet')),sha256=digest(LAB/(n+'.parquet'))) for n in
               ('feature_and_targets','stock_profiles','market_breadth')}))


if __name__=='__main__':
    from src.intelligence.research_job_guard import ResearchJob
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    main(ResearchJob(4*2**30))
