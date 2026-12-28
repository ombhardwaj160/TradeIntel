"""Sealed stock-only panel for the preregistered Phase 11 research."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.intelligence.phase10_stock import percentile
from src.intelligence.v2_stock_features import Panel, divide, signal_scores
from acquire_phase11 import HERE, ROOT, SPECIAL, SUNDAY

DESIGN = HERE/'RESEARCH_DESIGN.json'
EXTRA = ['downside_vol20','atr20','volume_consistency','zero_fraction20','market_r20','market_vol20']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    with Path(path).open('rb') as handle:
        from hashlib import file_digest
        return file_digest(handle, 'sha256').hexdigest()


def verify(path, expected):
    path = Path(path)
    if digest(path) != expected:
        raise ValueError(f'Hash mismatch for {path.name}')
    return path


def write_json(path, data):
    path = Path(path)
    partial = path.with_suffix('.tmp')
    partial.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    partial.replace(path)


def horizon_labels(panel, hi, lo, origin, cols, horizon):
    if origin + horizon >= len(panel.slate):
        raise ValueError('Horizon exceeds sealed calendar')
    window = slice(origin+1,origin+horizon+1)
    valid = panel.boundary[window,cols].all(axis=0)
    entry = panel.o[origin+1,cols]
    gross = np.where(valid, divide(panel.c[origin+horizon,cols],entry)-1,np.nan)
    high, low = hi[window,cols], lo[window,cols]
    maximum = np.where(valid,divide(high.max(axis=0),entry)-1,np.nan)
    minimum = np.where(valid,divide(low.min(axis=0),entry)-1,np.nan)
    return gross,maximum,minimum


def prepare():
    design = read(DESIGN)
    new = read(HERE/'PHASE11_ARCHIVE_RECEIPT.json')
    old = read(SUNDAY/'HISTORICAL_DATA_INVENTORY.json')
    dates = read(HERE/'NSE_ARCHIVE_SLATE.json')['regular']
    warm = old['session_slate'][-32:]
    slate = warm + dates
    recent = pd.read_parquet(verify(new['path'],new['sha256']))
    previous = pd.read_parquet(verify(old['panel']['path'],old['panel']['sha256']),filters=[('day','in',warm)])
    bridge = ('2023-11-10',SPECIAL,'2023-11-13',recent[recent.day.eq(SPECIAL)])
    bars = pd.concat([previous,recent[recent.day.ne(SPECIAL)]],ignore_index=True)
    panel = Panel(bars,slate,bridge=bridge)
    idx = ['exchange','isin','symbol','series']
    equity = bars[bars['isin'].str.startswith('INE')]
    def prices(field):
        return (equity.pivot(index='day',columns=idx,values=field)
                .reindex(index=slate,columns=panel.keys).to_numpy(float))
    hi, lo = prices('high'),prices('low')
    coverage = []
    data = []
    eval_end=design['v3_eval_origins'][1]
    zero_end=design['zero_fit_origins'][1]
    for slot in range(eval_end):
        i=len(warm)+slot
        day=dates[slot]
        frame,cols,universe=panel.features(i)
        trend,vol=panel.regime(i)
        market=panel.market[i-19:i+1]
        trail=panel.ret[i-19:i+1,cols]
        close=panel.c[i-19:i+1,cols]
        prev=panel.c[i-20:i,cols]
        high,low=hi[i-19:i+1,cols],lo[i-19:i+1,cols]
        volume=panel.v[i-19:i+1,cols]
        frame['downside_vol20']=np.sqrt(np.mean(np.minimum(trail,0)**2,axis=0))
        frame['atr20']=np.mean(divide(np.maximum(high-low,np.maximum(abs(high-prev),abs(low-prev))),prev),axis=0)
        frame['volume_consistency']=-divide(volume.std(axis=0,ddof=1),volume.mean(axis=0))
        frame['zero_fraction20']=(trail==0).mean(axis=0)
        frame['market_r20']=np.prod(1+market)-1
        frame['market_vol20']=np.std(market,ddof=1)
        frame['adv20']=volume.mean(axis=0)
        frame['value20']=np.mean(close*volume,axis=0)
        frame['liquidity_adjusted_reversion']=-frame.ret1/np.sqrt(np.maximum(frame.value20/1e6,1))
        market5=np.prod(1+market[-5:])-1
        if len(frame) >= 20:
            frame=frame.join(signal_scores(frame,day,market5).add_prefix('signal_'))
        frame['slot']=slot
        frame['session']=day
        frame['trend']=trend
        frame['volatility']=vol
        frame['universe']=universe
        frame['entry_open']=panel.o[i+1,cols]
        frame['entry_high']=hi[i+1,cols]
        frame['entry_low']=lo[i+1,cols]
        frame['entry_close']=panel.c[i+1,cols]
        frame['entry_previous']=panel.previous[i+1,cols]
        frame['entry_volume']=panel.v[i+1,cols]
        frame['execution_basis']=panel.boundary[i+1,cols]
        frame['entry_day']=slate[i+1]
        horizons=design['horizons'] if slot<zero_end else [1]
        for h in horizons:
            gross,high,low=horizon_labels(panel,hi,lo,i,cols,h)
            frame[f'actual_{h}']=gross
            frame[f'mfe_{h}']=high
            frame[f'mae_{h}']=low
        coverage.append(dict(slot=slot,origin=day,active_equities=universe,feature_eligible=len(frame),
                             h1_labels=int(frame.actual_1.notna().sum())))
        data.append(frame.reset_index())
    result=pd.concat(data,ignore_index=True).sort_values(['slot',*idx],kind='stable')
    return result,coverage,{'new':new['sha256'],'warm':old['panel']['sha256'],'calendar':digest(HERE/'NSE_ARCHIVE_SLATE.json')}


def frozen_scores(frame):
    import joblib
    from threadpoolctl import threadpool_limits

    audit=read(SUNDAY/'V2_RESULTS_AUDIT.json')
    run=Path(read(SUNDAY/'V2_RUN_RECEIPT.json')['run_directory'])
    candidates=['ranker','ridge','xgboost','lightgbm','residual','logistic_control']
    paths={name:verify(run/f'{name}.joblib',audit['results'][name]['sha256']) for name in candidates}
    pin=read(SUNDAY/'PROSPECTIVE_V2_RANKER_DRAFT.json')['code_and_artifact']['fit_transform_sha256']
    fit=read(verify(run/'transform.json',pin))
    fields=read(SUNDAY/'V2_SPEC.json')['features']
    x=frame[fields].replace([np.inf,-np.inf],np.nan).copy()
    x.loc[:,[f for f in fields if fit['missing_features'][f]]]=np.nan
    normalized=(x.fillna(pd.Series(fit['median']))-pd.Series(fit['center']))/pd.Series(fit['scale'])
    matrix=np.column_stack([normalized[fields],x[fields].isna()]).astype(np.float32)
    with threadpool_limits(limits=2):
        for name,path in paths.items():
            model=joblib.load(path)
            if hasattr(model,'n_jobs'):
                model.set_params(n_jobs=2)
            if hasattr(model,'booster_'):
                score=model.booster_.predict(matrix,num_threads=2)
            elif name=='logistic_control':
                score=model.predict_proba(matrix)[:,1]
            else:
                score=model.predict(matrix)
            frame['v2_'+name]=score
    return frame,{name:audit['results'][name]['sha256'] for name in candidates}|{'transform':pin}


def enrich(frame):
    scored=[]
    for _,group in frame.groupby('slot',sort=True):
        g=group.copy()
        rank=lambda name:percentile(g[name])
        g['signal_low_downside']=percentile(-g.downside_vol20)
        g['signal_low_atr']=percentile(-g.atr20)
        g['signal_low_residual_vol']=percentile(-g.residual_volatility20)
        for name in ('volume_consistency','liquidity_adjusted_reversion','value20'):
            g[f'signal_{name}']=rank(name)
        g['signal_volatility_expansion']=rank('vol_expansion')
        ranked=['v2_ranker','v2_xgboost','v2_lightgbm','v2_ridge','signal_low_vol_liquidity','signal_mean_reversion']
        scores=pd.DataFrame({name:rank(name) for name in ranked})
        g['signal_fixed_ensemble']=scores.mean(axis=1)
        g['signal_ranker_factor']=(scores.v2_ranker+scores.signal_low_vol_liquidity)/2
        trend=g.trend.iloc[0]
        if trend=='recovery':
            specialist=(rank('relative_volume')+rank('momentum5'))/2
        else:
            name={'bull':'signal_momentum5','bear':'signal_low_vol_liquidity'}.get(trend,'signal_vol_adjusted_reversion')
            specialist=g[name]
        g['signal_regime_router']=specialist
        diversity=scores[['v2_ranker','v2_xgboost','v2_lightgbm']]
        g['disagreement']=diversity.max(axis=1)-diversity.min(axis=1)
        required=read(SUNDAY/'V2_SPEC.json')['features']
        tests={'model_disagreement':g.disagreement>.35,'missing_input':~np.isfinite(g[required]).all(axis=1),
               'extreme_sigma':-g.negative_volatility20>.08,'low_liquidity':rank('value20')<.20,
               'unmoving_prices':g.zero_fraction20>=.25,'unreliable_regime':g.volatility.isin(['unknown','high'])}
        for name,values in tests.items():
            g['reject_'+name]=values
        g['critic_pass']=~pd.DataFrame(tests).any(axis=1)
        g['v2_order']=g.v2_ranker.rank(method='first',ascending=False)
        scored.append(g)
    return pd.concat(scored,ignore_index=True)


def seal(stored=False):
    frame,coverage,sources=prepare()
    frame,pins=frozen_scores(frame)
    frame=enrich(frame)
    path=ROOT/'research_panel.partial.parquet'
    frame.to_parquet(path,index=False,compression='zstd')
    pin=digest(path)
    final=ROOT/f'research_panel_{pin[:16]}.parquet'
    path.replace(final)
    receipt=dict(path=str(final),sha256=pin,rows=len(frame),coverage=coverage,parent_sources=sources,
                 v2=pins,design_sha256=digest(DESIGN),archive_receipt_sha256=digest(HERE/'PHASE11_ARCHIVE_RECEIPT.json'))
    write_json(HERE/'PHASE11_PANEL_RECEIPT.json',receipt)
    return frame,receipt
