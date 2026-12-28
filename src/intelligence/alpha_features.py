"""Causal alpha features and labels with explicit market/sector decomposition."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.intelligence.features import stock_features,BASE_FEATURES
from src.intelligence.labels import triple_barriers,BarrierSpec,close_times
from src.intelligence.costs import labelled_costs

EXTRA_FEATURES=['gap_today','momentum_acceleration','compression5_20','vol_expansion','rsi14','price_position20','liquidity_change','proxy_vwap20_deviation','volume_shock','return_skew60','downside_vol20','sector_ret1','sector_ret5','sector_ret20','market_ret1','market_vol20','us_ret1','us_ret5','vix_change','fx_ret1','us_stock_corr60','lead_lag_us1','cs_ret1','cs_acceleration','cs_compression','cs_gap','cs_volume_shock','cs_liquidity_change']
COMMON=['market_ret1','market_ret5','market_ret20','market_vol20','breadth_above20','breadth_advancers','hmm_risk_off','hmm_risk_on','hmm_high_vol','us_ret1','us_ret5','vix_change','fx_ret1','global_us_return','global_risk_return']
FEATURES=list(dict.fromkeys([f for f in BASE_FEATURES if f not in ('time_sin','time_cos','global_us_return','global_risk_return')]+EXTRA_FEATURES))
ALPHA=[f for f in FEATURES if f not in COMMON]


def enrich_stock(frame):
    x=stock_features(frame);c=frame.close;r=c.pct_change();range_pct=(frame.high-frame.low)/c
    x['gap_today']=(frame.open/c.shift(1)-1)*100
    x['momentum_acceleration']=x.ret5-x.ret20/4
    x['compression5_20']=range_pct.rolling(5).mean()/range_pct.rolling(20).mean().replace(0,np.nan)
    x['vol_expansion']=r.rolling(5).std()/r.rolling(20).std().replace(0,np.nan)
    change=c.diff();up=change.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();down=(-change.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean();x['rsi14']=100-100/(1+up/down.replace(0,np.nan))
    low=frame.low.rolling(20).min();high=frame.high.rolling(20).max();x['price_position20']=(c-low)/(high-low).replace(0,np.nan)
    turnover=c*frame.volume;x['liquidity_change']=np.log((turnover.rolling(5).mean()+1)/(turnover.shift(5).rolling(20).mean()+1))
    # A daily typical-price volume-weighted proxy, never labelled true session VWAP.
    typical=(frame.high+frame.low+c)/3;proxy=(typical*frame.volume).rolling(20).sum()/frame.volume.rolling(20).sum().replace(0,np.nan);x['proxy_vwap20_deviation']=(c/proxy-1)*100
    log_volume=np.log1p(frame.volume);x['volume_shock']=(log_volume-log_volume.shift(1).rolling(20).mean())/log_volume.shift(1).rolling(20).std().replace(0,np.nan)
    x['return_skew60']=r.rolling(60).skew();x['downside_vol20']=np.sqrt(r.clip(upper=0).pow(2).rolling(20).mean())*100
    return x.replace([np.inf,-np.inf],np.nan)


def build_alpha_panel(archive,pool,global_context=None):
    market,version=archive.load('NSE:NIFTY50')
    if market.empty:raise ValueError('Observed market reference is required')
    m=stock_features(market);m['market_vol20']=m.vol20
    from src.intelligence.regimes import market_regimes
    hmm,_=market_regimes(m[['origin_time','close']]);m=m.merge(hmm,on='origin_time',how='left')
    for h in (1,5,20):
        m[f'label_market_{h}']=(market.close.shift(-h)/market.close-1)*100
    m['label_market_open_return1']=(market.close.shift(-1)/market.open.shift(-1)-1)*100
    context=m[['origin_time','ret1','ret5','ret20','market_vol20','hmm_risk_off','hmm_risk_on','hmm_high_vol']+[f'label_market_{h}' for h in (1,5,20)]+['label_market_open_return1']].rename(columns={'ret1':'market_ret1','ret5':'market_ret5','ret20':'market_ret20'})
    benchmark_dates=pd.DatetimeIndex(m.origin_time);position={t:i for i,t in enumerate(benchmark_dates)};parts=[];excluded=[];versions={}
    inventory=archive.inventory()
    for n,meta in enumerate(pool):
        ident=meta['instrument'];v=inventory.get(ident)
        if not v or v['metadata']['rows']<750:excluded.append(dict(instrument=ident,reason='Fewer than 750 sourced daily bars'));continue
        frame,_=archive.load(ident)
        if len(frame)<750:continue
        x=enrich_stock(frame);events=triple_barriers(frame,BarrierSpec(horizon=1));costs=labelled_costs(events,x.average_volume)
        for col in events:
            if col!='origin_time':x[col]=events[col].to_numpy()
        for col in ('net_return_pct','quantity','estimated_charges','cost_pct','meta_profitable','liquidity_ok','participation'):x[col]=costs[col].to_numpy()
        for h in (1,5,20):
            x[f'label_return_{h}']=(frame.close.shift(-h)/frame.close-1)*100;x[f'label_end_{h}']=x.origin_time.shift(-h)
        x['label_open_return1']=(frame.close.shift(-1)/frame.open.shift(-1)-1)*100
        x['label_gap_ok']=events.outcome.ne('CANCELLED_GAP')&events.target_before_stop.notna()
        # Forward entry must be the next actual observed benchmark session.
        indices=x.origin_time.map(position);next_indices=indices.shift(-1)
        continuous=next_indices-indices==1
        for col in ('label_return_1','label_open_return1'):x.loc[~continuous,col]=np.nan
        sector=meta.get('sector') or 'Unclassified'
        if str(sector).strip().lower() in ('general','unknown','unclassified','other','others','n/a','none',''):sector='Unclassified'
        x['instrument']=ident;x['sector']=sector;x['name']=meta.get('name',ident);x['source_version']=v['id']
        x['liquidity_at_origin']=(frame.close*frame.volume).rolling(20).mean()
        x['input_available']=x.warm&(x.average_volume>0)&(frame.volume>0)&(x.vol20>0)&(x.liquidity_at_origin>=10000000.)
        x=x[x.warm].copy()
        # Store numeric payload efficiently; float32 does not change source archive.
        for col in x.select_dtypes(include=['float64']).columns:x[col]=x[col].astype('float32')
        parts.append(x);versions[ident]=v['id']
        if (n+1)%100==0:print('Feature histories',n+1,'rows',sum(len(g) for g in parts),flush=True)
    if not parts:raise ValueError('No eligible sourced histories')
    p=pd.concat(parts,ignore_index=True).sort_values(['origin_time','instrument']).reset_index(drop=True);del parts
    p=pd.merge_asof(p,context.sort_values('origin_time'),on='origin_time',direction='backward',tolerance=pd.Timedelta('1d'))
    for h in (1,5,20):p[f'label_market_residual_{h}']=p[f'label_return_{h}']-p[f'label_market_{h}']
    grouped=p.groupby(['origin_time','sector'],observed=True)
    for h in (1,5,20):
        count=grouped[f'label_return_{h}'].transform('count');total=grouped[f'label_return_{h}'].transform('sum');peer=(total-p[f'label_return_{h}'])/(count-1).replace(0,np.nan)
        valid=(count>=5)&p.sector.ne('Unclassified');p[f'label_sector_{h}']=peer.where(valid);p[f'label_sector_residual_{h}']=(p[f'label_return_{h}']-peer).where(valid)
    for n in (1,5,20):
        col=f'ret{n}';count=grouped[col].transform('count');peer=(grouped[col].transform('sum')-p[col])/(count-1).replace(0,np.nan)
        p[f'sector_ret{n}']=peer.where((count>=5)&p.sector.ne('Unclassified'))
    for n in (5,20):p[f'sector_relative{n}']=p[f'ret{n}']-p[f'sector_ret{n}'];p[f'market_relative{n}']=p[f'ret{n}']-p[f'market_ret{n}']
    by_date=p.groupby('origin_time',observed=True);p['breadth_above20']=by_date.above20.transform('mean');p['breadth_advancers']=by_date.ret1.transform(lambda x:(x>0).mean())
    for target,feature in [('rank_momentum','return_vol20'),('rank_liquidity','log_turnover'),('rank_volatility','vol20'),('cs_ret1','ret1'),('cs_acceleration','momentum_acceleration'),('cs_compression','compression5_20'),('cs_gap','gap_today'),('cs_volume_shock','volume_shock'),('cs_liquidity_change','liquidity_change')]:p[target]=by_date[feature].rank(pct=True)
    p['beta60']=np.nan;p['us_stock_corr60']=np.nan;p['lead_lag_us1']=np.nan
    for key in ('us_ret1','us_ret5','vix_change','fx_ret1'):
        data=(global_context or {}).get(key)
        if data is None:p[key]=np.nan
        else:p=pd.merge_asof(p.sort_values('origin_time'),data.sort_values('available_at')[['available_at',key]],left_on='origin_time',right_on='available_at',direction='backward',tolerance=pd.Timedelta('5d')).drop(columns='available_at')
    for ident,g in p.groupby('instrument',sort=False,observed=True):
        beta=g.ret1.rolling(60).cov(g.market_ret1)/g.market_ret1.rolling(60).var().replace(0,np.nan);p.loc[g.index,'beta60']=beta.to_numpy()
        if g.us_ret1.notna().sum()>60:
            p.loc[g.index,'us_stock_corr60']=g.ret1.rolling(60).corr(g.us_ret1).to_numpy();p.loc[g.index,'lead_lag_us1']=g.ret1.shift(1).rolling(60).corr(g.us_ret1).to_numpy()
    p['primary_signal']&=(p.market_relative20>0)&(p.sector_relative20>0)
    p['cross_section_size']=by_date.instrument.transform('size')
    for col in p.select_dtypes(include=['float64']).columns:p[col]=p[col].astype('float32')
    for col in ('instrument','sector','name','source_version','outcome','side'):p[col]=p[col].astype('category')
    return p,dict(stocks=len(versions),rows=len(p),excluded=excluded,versions=versions,benchmark_version=version['id'],survivorship_verified=False,historical_sectors_verified=False,global_availability='Conservative market-close proxies; original dissemination timestamps unverified',cost_basis='Conservative delivery scenario for one-day research execution; includes DP and assumed friction',unavailable_signals=['Genuine order-book/tape without authenticated feed','Long timestamp-verified institutional/earnings/options history where not supplied'])
