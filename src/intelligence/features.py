"""Trailing, volatility-normalised features and cross-sectional context."""
import numpy as np
import pandas as pd
from src.intelligence.labels import close_times,triple_barriers,BarrierSpec
from src.intelligence.costs import labelled_costs,CostPolicy

BASE_FEATURES=['ret1','ret5','ret20','return_vol1','return_vol5','return_vol20','trend20','trend60',
               'vol20','vol_ratio','ewma_vol','range_vol','body','upper_wick','lower_wick','rvol20',
               'volume_price_divergence','log_turnover','illiquidity','drawdown60','breakout20','failed_breakout',
               'market_ret5','market_ret20','market_relative5','market_relative20','sector_relative5','sector_relative20',
               'beta60','breadth_above20','breadth_advancers','rank_momentum','rank_liquidity','rank_volatility',
               'hmm_risk_off','hmm_risk_on','hmm_high_vol','global_us_return','global_risk_return','time_sin','time_cos']


def stock_features(frame,timeframe='1d'):
    d=frame.copy().reset_index(drop=True);c=d.close;r=c.pct_change();vol=r.rolling(20).std();eps=1e-8
    x=pd.DataFrame(index=d.index)
    for n in (1,5,20):
        x[f'ret{n}']=(c/c.shift(n)-1)*100
        x[f'return_vol{n}']=(c/c.shift(n)-1)/(vol*np.sqrt(n)+eps)
    for n in (20,60):x[f'trend{n}']=(c/c.rolling(n).mean()-1)/(vol*np.sqrt(n)+eps)
    x['vol20']=vol*100;x['vol_ratio']=vol/(r.rolling(60).std()+eps)
    x['ewma_vol']=np.sqrt(r.pow(2).ewm(alpha=.06,adjust=False).mean())*100
    x['range_vol']=(d.high-d.low)/c/(vol+eps)
    candle=(d.high-d.low).replace(0,np.nan)
    x['body']=(c-d.open)/candle;x['upper_wick']=(d.high-pd.concat([c,d.open],axis=1).max(axis=1))/candle
    x['lower_wick']=(pd.concat([c,d.open],axis=1).min(axis=1)-d.low)/candle
    x['rvol20']=d.volume/(d.volume.shift(1).rolling(20).mean()+eps)
    x['volume_price_divergence']=np.sign(x.ret20)*(np.log(np.maximum(x.rvol20,1e-6)))
    turnover=(d.close*d.volume).shift(1).rolling(20).mean()
    x['log_turnover']=np.log1p(turnover)
    x['illiquidity']=(r.abs()/(d.close*d.volume).replace(0,np.nan)).rolling(20).mean()*1e8
    x['drawdown60']=(c/c.rolling(60).max()-1)*100
    resistance=d.high.shift(1).rolling(20).max()
    x['breakout20']=(c>resistance).astype(float)
    x['failed_breakout']=((c.shift(1)>resistance.shift(1))&(c<resistance.shift(1))).astype(float)
    x['timestamp']=d.timestamp;x['origin_time']=pd.DatetimeIndex(close_times(d,timeframe)).tz_convert('UTC')
    x['close']=c;x['average_volume']=d.volume.shift(1).rolling(20).mean()
    x['above20']=(c>c.rolling(20).mean()).astype(float)
    x['primary_signal']=((x.return_vol20>0)&(x.trend20>0)&(x.rvol20>.8)).astype(bool)
    local=pd.to_datetime(d.timestamp,utc=True).dt.tz_convert('Asia/Kolkata')
    phase=(local.dt.hour*60+local.dt.minute-555)/375*2*np.pi
    x['time_sin']=np.sin(phase) if timeframe=='5m' else 0.
    x['time_cos']=np.cos(phase) if timeframe=='5m' else 0.
    x['warm']=c.rolling(200 if timeframe=='1d' else 100).count().ge(200 if timeframe=='1d' else 100)
    return x.replace([np.inf,-np.inf],np.nan)


def attach_context(panel,market,regimes=None,global_series=None):
    p=panel.sort_values(['origin_time','instrument']).reset_index(drop=True)
    m=stock_features(market,'1d') if 'origin_time' not in market else market.copy()
    context=m[['origin_time','ret5','ret20','ret1']].rename(columns={'ret5':'market_ret5','ret20':'market_ret20','ret1':'market_ret1'}).sort_values('origin_time')
    if regimes is not None:context=context.merge(regimes,on='origin_time',how='left',validate='one_to_one')
    p=pd.merge_asof(p,context,on='origin_time',direction='backward',tolerance=pd.Timedelta('4d'))
    p['market_relative5']=p.ret5-p.market_ret5;p['market_relative20']=p.ret20-p.market_ret20
    by=p.groupby(['origin_time','sector'],dropna=False)
    for n in (5,20):
        series=p[f'ret{n}'];total=by[f'ret{n}'].transform('sum');count=by[f'ret{n}'].transform('count')
        # Exclude the stock itself; single-stock sectors stay unavailable.
        peer=(total-series)/(count-1).replace(0,np.nan)
        p[f'sector_relative{n}']=series-peer
    dates=p.groupby('origin_time')
    p['breadth_above20']=dates.above20.transform('mean');p['breadth_advancers']=dates.ret1.transform(lambda x:(x>0).mean())
    p['rank_momentum']=dates.return_vol20.rank(pct=True);p['rank_liquidity']=dates.log_turnover.rank(pct=True);p['rank_volatility']=dates.vol20.rank(pct=True)
    p['beta60']=np.nan
    for _,g in p.groupby('instrument',sort=False):
        covariance=g.ret1.rolling(60).cov(g.market_ret1)
        variance=g.market_ret1.rolling(60).var().replace(0,np.nan)
        p.loc[g.index,'beta60']=(covariance/variance).to_numpy()
    for key in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
        if key not in p:p[key]=np.nan
    for key in ('global_us_return','global_risk_return'):
        data=(global_series or {}).get(key)
        if data is None:p[key]=np.nan
        else:
            data=data[['available_at',key]].sort_values('available_at')
            p=pd.merge_asof(p.sort_values('origin_time'),data,left_on='origin_time',right_on='available_at',direction='backward',tolerance=pd.Timedelta('5d')).drop(columns='available_at')
    p['primary_signal']&=(p.market_relative20>0)&(p.sector_relative20>0)
    return p.replace([np.inf,-np.inf],np.nan).sort_values(['origin_time','instrument']).reset_index(drop=True)


def build_panel(archive,pool,horizon=5,timeframe='1d',cost_policy=CostPolicy(),asof=None):
    pieces=[];excluded=[];versions={};metadata={r['instrument']:r for r in pool}
    source=archive.inventory(timeframe)
    for ident,info in metadata.items():
        frame,v=archive.load(ident,timeframe)
        if frame.empty:excluded.append(dict(instrument=ident,reason='Missing history'));continue
        if asof is not None:
            times=pd.DatetimeIndex(close_times(frame,timeframe)).tz_convert('UTC')
            frame=frame[times<=pd.Timestamp(asof)].reset_index(drop=True)
        if len(frame)<(750 if timeframe=='1d' else 1500):excluded.append(dict(instrument=ident,reason='Insufficient history'));continue
        x=stock_features(frame,timeframe)
        labels=triple_barriers(frame,BarrierSpec(horizon=horizon),timeframe)
        fees=labelled_costs(labels,x.average_volume,cost_policy,'delivery' if timeframe=='1d' else 'intraday')
        for key in labels:
            if key!='origin_time':x[key]=labels[key].to_numpy()
        for h in ((1,5,20) if timeframe=='1d' else (3,12)):
            x[f'fixed_return_{h}']=(frame.close.shift(-h)/frame.close-1)*100
            x[f'fixed_end_{h}']=x.origin_time.shift(-h)
        for key in fees:x[key]=fees[key].to_numpy()
        x['instrument']=ident;x['sector']=info.get('sector','Unclassified');x['name']=info.get('name',ident)
        x['source_version']=v['id'];x['source_observed_at']=v['observed_at']
        x=x[x.warm].copy()
        pieces.append(x);versions[ident]=v['id']
    if not pieces:raise ValueError('No sufficiently long sourced histories for this horizon')
    p=pd.concat(pieces,ignore_index=True)
    market,_=archive.load('NSE:NIFTY50',timeframe)
    if market.empty:raise ValueError('Verified benchmark history required')
    market=stock_features(market,timeframe)
    regimes=None
    if timeframe=='1d':
        from src.intelligence.regimes import market_regimes
        regimes,_=market_regimes(market[['origin_time','close']])
    p=attach_context(p,market,regimes)
    return p,dict(versions=versions,excluded=excluded,stocks=len(versions),rows=len(p),timeframe=timeframe,horizon=horizon,
                  historical_membership_verified=False,corporate_actions_verified=False,cost_policy=cost_policy.to_dict(),
                  sector_reference='Contemporaneous leave-one-out peer basket from the declared current research pool; historical classification/membership unverified')
