"""Cross-sectional results with session-level uncertainty and coverage."""
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score, roc_auc_score

from phase11_panel import DESIGN, HERE, read, write_json


def number(value):
    return float(value) if np.isfinite(value) else None


def interval(values, block, alpha=.05):
    values=np.asarray(values,dtype=float)
    n=len(values)
    if np.isfinite(values).sum()<max(20,block*3):
        return [None,None]
    rng=np.random.default_rng(11)
    starts=rng.integers(0,n-block+1,size=(2000,int(np.ceil(n/block))))
    indices=(starts[:,:,None]+np.arange(block)).reshape(2000,-1)[:,:n]
    sample=np.nanmean(values[indices],axis=1)
    return [number(p) for p in np.nanquantile(sample,[alpha/2,1-alpha/2])]


def ranking_day(group, score, h):
    ordered=group.sort_values(score,ascending=False,kind='stable')
    actual=f'actual_{h}'
    good=ordered.dropna(subset=[actual,score])
    if len(good)<100:
        return {}
    y=good[actual]
    top=ordered.head(20)
    bottom=ordered.tail(20)
    relevance=np.minimum(4,np.ceil(5*y.rank(method='average',pct=True))-1)
    candidates=top[actual]
    records=dict(ic=good[score].corr(y,method='spearman'),paired=len(good),eligible=len(ordered),
                 spread=top[actual].mean()-bottom[actual].mean(),
                 ndcg20=ndcg_score([relevance.to_numpy()],[good[score].to_numpy()],k=20),
                 top20_hit=candidates.dropna().gt(0).mean(),top20_coverage=candidates.notna().mean(),
                 top20_return_std=candidates.std(),top20_downside=np.sqrt((candidates.clip(upper=0)**2).mean()),
                 top20_mfe=top[f'mfe_{h}'].mean(),top20_mae=top[f'mae_{h}'].mean())
    for k in (1,5,10,20):
        records[f'top{k}_gross']=ordered.head(k)[actual].mean()
    return records


def summarize_ranking(frame):
    design=read(DESIGN)
    lo,hi=design['zero_fit_origins']
    cohorts=list(frame.groupby('slot',sort=True))
    scores=[c for c in frame.columns if c.startswith(('signal_','v2_')) and c!='v2_order']
    daily=[]
    turnover={}
    for slot,g in cohorts:
        for name in scores:
            top=set(g.nlargest(20,name,keep='first')['isin'])
            original=turnover.get(name,set())
            change=1-len(top&original)/20 if original else np.nan
            turnover[name]=top
            for h in design['horizons']:
                stats=ranking_day(g,name,h)
                if stats:
                    daily.append(dict(slot=slot,session=g.session.iloc[0],trend=g.trend.iloc[0],
                                      volatility=g.volatility.iloc[0],candidate=name,horizon=h,
                                      observed_top20_change=change,**stats))
    table=pd.DataFrame(daily)
    if table.empty:
        raise ValueError('No matched session for zero-fit rank evaluation')
    summaries=[]
    stability=[]
    base=table[table.candidate.eq('signal_low_vol_liquidity')].set_index(['horizon','slot']).ic
    for (h,name),g in table.groupby(['horizon','candidate'],sort=True):
        aligned=g.set_index('slot').ic.reindex(range(lo,hi))
        delta=aligned-base.loc[h].reindex(aligned.index)
        dependence=max(10,h)
        bounds=interval(delta,dependence)
        numeric=g.select_dtypes(include='number').drop(columns=['slot','horizon']).mean().to_dict()
        summaries.append(dict(horizon=h,candidate=name,dates=len(g),scheduled_dates=hi-lo,
                              nonoverlap_dates=int((g.slot%h==0).sum()),
                              nonoverlap_ic=g.loc[g.slot%h==0,'ic'].mean(),positive_ic_fraction=(g.ic>0).mean(),
                              block_length=dependence,ic_block_low=interval(aligned,dependence)[0],
                              ic_block_high=interval(aligned,dependence)[1],
                              difference_vs_lowvol_liquidity=delta.mean(),difference_block_low=bounds[0],
                              difference_block_high=bounds[1],**numeric))
        for axis in ('trend','volatility'):
            for label,piece in g.groupby(axis,sort=True):
                stability.append(dict(horizon=h,candidate=name,slice=axis,value=label,dates=len(piece),
                                      ic=piece.ic.mean(),positive_ic_fraction=(piece.ic>0).mean(),
                                      top20_gross=piece.top20_gross.mean(),spread=piece.spread.mean()))
    pd.DataFrame(summaries).to_csv(HERE/'MULTI_HORIZON_RESULTS.csv',index=False)
    pd.DataFrame(stability).to_csv(HERE/'RANKER_STABILITY_RESULTS.csv',index=False)
    return pd.DataFrame(summaries),table


def direction_summary(frame):
    length=read(DESIGN)['zero_fit_origins'][1]
    confidence=[]
    direction=[]
    points=['v2_ridge','v2_xgboost','v2_lightgbm']
    for name in [*points,'v2_logistic_control','zero_point']:
        rows=[]
        for slot,g in frame.groupby('slot',sort=True):
            g=g.dropna(subset=['actual_1'])
            y=g.actual_1.gt(0)
            if y.nunique()!=2:
                continue
            z=g[name] if name!='zero_point' else pd.Series(0.,index=g.index)
            binary=z.ge(.5) if name=='v2_logistic_control' else z.gt(0)
            rows.append(dict(slot=slot,actual=g.actual_1.mean(),up=y.mean(),predicted_up=binary.mean(),
                             ordinary=binary.eq(y).mean(),balanced=(binary[y].mean()+(~binary[~y]).mean())/2,
                             auc=roc_auc_score(y,z),mae=(z-g.actual_1).abs().mean() if name!='v2_logistic_control' else np.nan,
                             predicted_return=z.mean() if name!='v2_logistic_control' else np.nan,
                             mean_probability=z.mean() if name=='v2_logistic_control' else np.nan,
                             brier=((z-y)**2).mean() if name=='v2_logistic_control' else np.nan,
                             baseline_not_up=1-y.mean(),n=len(g),std_score=z.std()))
        stats=pd.DataFrame(rows)
        direction.append(dict(model=name,dates=len(stats),stock_dates=int(stats.n.sum()),
                              **{k:number(v) for k,v in stats.drop(columns=['slot','n']).mean().items()}))

    for band in (.60,.70,.80,.90,'top_1pct','top_5pct','top_10pct'):
        builder=[]
        for slot,g in frame.groupby('slot',sort=True):
            probability=g.v2_logistic_control
            strength=np.maximum(probability,1-probability)
            if isinstance(band,float):
                selected=g[strength.ge(band)]
            else:
                fraction=int(band[4:-3])/100
                selected=g.loc[strength.nlargest(max(1,round(fraction*len(g)))).index]
            valid=selected.dropna(subset=['actual_1'])
            if valid.empty:
                continue
            p=valid.v2_logistic_control
            y=valid.actual_1.gt(0)
            call=p.ge(.5)
            builder.append(dict(slot=slot,n=len(valid),accuracy=(call==y).mean(),up=y.mean(),
                                balance=(call[y].mean()+(~call[~y]).mean())/2 if y.nunique()==2 else np.nan,
                                confidence=np.maximum(p,1-p).mean(),brier=((p-y)**2).mean(),
                                long_gross=valid.loc[call,'actual_1'].mean()))
        s=pd.DataFrame(builder)
        if s.empty:
            confidence.append(dict(band=band,dates=0,n=0,coverage=0.))
            continue
        aligned=s.set_index('slot').reindex(range(length))
        better_up=aligned.accuracy-aligned.up
        better_not=aligned.accuracy-(1-aligned.up)
        confidence.append(dict(band=band,dates=len(s),n=int(s.n.sum()),coverage=float(s.n.sum()/frame.actual_1.notna().sum()),
                               baseline_not_up=1-s.up.mean(),vs_up_5=interval(better_up,5),
                               vs_not_up_5=interval(better_not,5),vs_up_10=interval(better_up,10),
                               vs_not_up_10=interval(better_not,10),
                               **{k:number(v) for k,v in s.drop(columns=['slot','n']).mean().items()}))
    correlations={}
    columns=['v2_ridge','v2_xgboost','v2_lightgbm','v2_ranker','signal_low_vol_liquidity','signal_mean_reversion']
    score_corr=[]
    error_corr=[]
    for _,g in frame.groupby('slot',sort=True):
        score_corr.append(g[columns].corr(method='spearman').to_numpy())
        error_corr.append(g[points].sub(g.actual_1,axis=0).corr().to_numpy())
    for label,values,names in [('rank',score_corr,columns),('absolute_error',error_corr,points)]:
        correlations[label]=pd.DataFrame(np.nanmean(values,axis=0),columns=names,index=names).to_dict()
    result=dict(direction=direction,confidence=confidence,correlations=correlations)
    write_json(HERE/'DIRECTION_AND_ENSEMBLE.json',result)
    return result


def factor_diagnostics(frame):
    tracks=[]
    profiles=[]
    for slot,g in frame.groupby('slot',sort=True):
        for column in ('beta20','value20','zero_fraction20','negative_volatility20'):
            bucket=np.minimum(4,np.ceil(5*g[column].rank(pct=True))-1)
            for level,piece in g.groupby(bucket):
                matched=piece.dropna(subset=['actual_1'])
                if len(matched)<30:
                    continue
                y=matched.actual_1
                tracks.append(dict(slot=slot,slice=column,quintile=level,rows=len(matched),
                                   lowvol_liq_ic=matched.signal_low_vol_liquidity.corr(y,method='spearman'),
                                   ranker_ic=matched.v2_ranker.corr(y,method='spearman'),
                                   stock_vol=-matched.negative_volatility20.mean(),actual=y.mean()))
        for name in ['v2_ranker','signal_low_vol_liquidity','signal_random_seed_10']:
            selected=g.nlargest(20,name,keep='first')
            actual=selected.actual_1.dropna()
            profiles.append(dict(candidate=name,slot=slot,beta=selected.beta20.mean(),turnover_value=selected.value20.median(),
                                 zero_fraction=selected.zero_fraction20.mean(),daily_sigma=-selected.negative_volatility20.mean(),
                                 high_tail=actual.abs().gt(.05).mean(),downside=np.sqrt((actual.clip(upper=0)**2).mean()),
                                 invalid=selected.actual_1.isna().mean()))
    tabs=pd.DataFrame(tracks).drop(columns=['slot']).groupby(['slice','quintile']).mean().reset_index()
    summary=pd.DataFrame(profiles).drop(columns=['slot']).groupby('candidate').mean().reset_index()
    tabs.to_csv(HERE/'FACTOR_CONFOUND_DIAGNOSTICS.csv',index=False)
    write_json(HERE/'TOP_SELECTION_FEATURE_PROFILES.json',{x['candidate']:{k:number(v) for k,v in x.items() if k!='candidate'}
                                                            for x in summary.to_dict(orient='records')})
