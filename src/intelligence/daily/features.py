"""Build new-session causal inputs without rewriting any historical panel."""
import time
import numpy as np
import pandas as pd
from src.intelligence.alpha_features import enrich_stock
from src.intelligence.features import stock_features
from src.intelligence.selective.features import extra_features,attach_interactions,FEATURES
from src.intelligence.labels import close_times
from src.intelligence.regimes import market_regimes
from src.intelligence.daily.calendar import IST
from src.intelligence.selective.costs import quantity_arrays,fee_arrays


def build(archive,universe,market,globals_,session,deadline):
    market=market[pd.to_datetime(market.timestamp,utc=True).dt.tz_convert(IST).dt.date<=session].reset_index(drop=True);m=stock_features(market);hmm,failures=market_regimes(m[['origin_time','close']]);m=m.merge(hmm,on='origin_time');m=m.rename(columns={'ret1':'market_ret1','ret5':'market_ret5','ret20':'market_ret20','vol20':'market_vol20'});context=m[['origin_time','market_ret1','market_ret5','market_ret20','market_vol20','hmm_risk_off','hmm_risk_on','hmm_high_vol']];times=pd.DatetimeIndex(context.origin_time);origin=times[-1];rows=[];excluded=[]
    for number,meta in enumerate(universe):
        if time.monotonic()>deadline:raise TimeoutError('Daily feature generation reached its deadline')
        ident=meta['instrument'];d,v=archive.load(ident);d=d[pd.to_datetime(d.timestamp,utc=True).dt.tz_convert(IST).dt.date<=session].reset_index(drop=True)
        if len(d)<750 or pd.Timestamp(d.iloc[-1].timestamp).tz_convert(IST).date()!=session:
            excluded.append(dict(instrument=ident,reason='Missing current session or fewer than 750 observed bars'));continue
        x=enrich_stock(d)
        for c in x.select_dtypes(include=['float64']).columns:x[c]=x[c].astype('float32')
        x=x.merge(context,on='origin_time',how='left')
        for key in ('us_ret1','us_ret5','vix_change','fx_ret1'):
            data=globals_.get(key)
            if data is None:x[key]=np.nan
            else:x=pd.merge_asof(x.sort_values('origin_time'),data.sort_values('available_at')[['available_at',key]],left_on='origin_time',right_on='available_at',direction='backward',tolerance=pd.Timedelta('5d')).drop(columns='available_at')
        x['beta60']=x.ret1.rolling(60).cov(x.market_ret1)/x.market_ret1.rolling(60).var().replace(0,np.nan);x['us_stock_corr60']=x.ret1.rolling(60).corr(x.us_ret1);x['lead_lag_us1']=x.ret1.shift(1).rolling(60).corr(x.us_ret1)
        extra=extra_features(d).iloc[-1];r=x.iloc[-1].to_dict();r.update({c:extra[c] for c in extra.index if c!='origin_time'});sector=meta.get('sector') or 'Unclassified'
        if str(sector).lower() in ('general','unknown','other','others','n/a','none',''):sector='Unclassified'
        past=pd.DatetimeIndex(close_times(d.tail(21),'1d')).tz_convert('UTC');complete=len(past)==21 and list(past)==list(times[-21:]);volatility=float(d.close.pct_change().rolling(20).std().iloc[-1]);adv=float(d.volume.shift(1).rolling(20).mean().iloc[-1]);liquid=float((d.close*d.volume).rolling(20).mean().iloc[-1])>=1e7
        r.update(instrument=ident,name=meta.get('name',ident),sector=sector,source_version=v['id'],volatility=volatility,average_volume=adv,past_sessions_complete=complete,input_available=bool(r['warm'] and liquid and adv>0 and d.volume.iloc[-1]>0 and volatility>0),timestamp=d.iloc[-1].timestamp)
        rows.append(r)
        if (number+1)%200==0:print('Daily feature histories',number+1,flush=True)
    if not rows:raise ValueError('No current sourced stock histories')
    p=pd.DataFrame(rows);by=p.groupby('sector',observed=True)
    for n in (1,5,20):
        count=by[f'ret{n}'].transform('count');peer=(by[f'ret{n}'].transform('sum')-p[f'ret{n}'])/(count-1).replace(0,np.nan);p[f'sector_ret{n}']=peer.where((count>=5)&p.sector.ne('Unclassified'))
    for n in (5,20):p[f'sector_relative{n}']=p[f'ret{n}']-p[f'sector_ret{n}'];p[f'market_relative{n}']=p[f'ret{n}']-p[f'market_ret{n}']
    p['breadth_above20']=p.above20.mean();p['breadth_advancers']=(p.ret1>0).mean()
    for target,feature in [('rank_momentum','return_vol20'),('rank_liquidity','log_turnover'),('rank_volatility','vol20'),('cs_ret1','ret1'),('cs_acceleration','momentum_acceleration'),('cs_compression','compression5_20'),('cs_gap','gap_today'),('cs_volume_shock','volume_shock'),('cs_liquidity_change','liquidity_change')]:p[target]=p[feature].rank(pct=True)
    p['cross_section_size']=len(p);vix,_=archive.load('NSE:INDIAVIX');vix=vix[pd.to_datetime(vix.timestamp,utc=True).dt.tz_convert(IST).dt.date<=session]
    p['india_vix']=float(vix.iloc[-1].close) if len(vix) and pd.Timestamp(vix.iloc[-1].timestamp).tz_convert(IST).date()==session else np.nan;p['india_vix_change']=float(vix.close.pct_change().iloc[-1]*100) if len(vix)>1 and p.india_vix.notna().all() else np.nan
    p=attach_interactions(p);p['primary_signal']&=(p.market_relative20>0)&(p.sector_relative20>0)
    from src.intelligence.reliability import require_market_context
    require_market_context(p)
    return p,dict(current_cross_section=len(p),excluded=excluded,hmm_failures=failures,source_date=str(session),price_filling=False,market_context_complete=True,missing_sector_context=int(p.sector_ret5.isna().sum()),complete_recent_session_paths=int(p.past_sessions_complete.sum()),source_versions={str(r.instrument):str(r.source_version) for r in p.itertuples()})


def horizon_inputs(frame,horizon,calendar,session):
    f=frame.copy();window=calendar.entry_window(session,pd.Timestamp.now(tz=IST).to_pydatetime());due=pd.Timestamp(window['entry_due']);last=calendar.following(session,horizon);planned=pd.Timestamp(last,tz=IST)+pd.Timedelta(hours=16);f['entry_due']=due;f['decision_time']=due-pd.Timedelta(minutes=15);f['planned_exit']=planned;f['horizon']=horizon;f['known_price']=f.close
    stop=f.close.to_numpy()*(1-np.maximum(.002,f.volatility.to_numpy()*np.sqrt(horizon)));q=quantity_arrays(f.close,stop,f.volatility,f.average_volume,[due]*len(f),[planned]*len(f));fees=fee_arrays(f.close,f.close,q,[due]*len(f),[planned]*len(f),f.volatility,f.average_volume)
    f['known_cost_floor']=100*fees.charges.to_numpy()/(f.close*np.maximum(q,1));f['known_quantity']=q
    for name in FEATURES:
        if name not in f:f[name]=np.nan
        f[name]=f[name].astype('float32')
    return f[f.input_available&f.past_sessions_complete&(f.known_quantity>=1)].copy()
