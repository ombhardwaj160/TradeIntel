"""Causal feature/label construction and purged walk-forward statistics."""
import numpy as np
import pandas as pd

FEATURES = ['r1','r5','r20','vol20','sma20','sma50','sma200','range','atr','volume_ratio','rsi','drawdown']


def dataset(frame, horizon=5):
    if horizon not in (1,5,20): raise ValueError('Supported horizons: 1, 5 or 20 sessions')
    required=['timestamp','open','high','low','close','volume']
    if not set(required).issubset(frame): raise ValueError('Missing OHLCV columns')
    df=frame[required].copy()
    df['timestamp']=pd.to_datetime(df.timestamp,utc=True,errors='raise')
    if df.timestamp.duplicated().any() or not df.timestamp.is_monotonic_increasing:
        raise ValueError('Duplicate or unsorted timestamps')
    values=df[required[1:]].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(values).all().all() or (values[['open','high','low','close']]<=0).any().any() or (values.volume<0).any():
        raise ValueError('Invalid or missing prices/volume; do not silently compress the time series')
    if ((values.high<values[['open','low','close']].max(axis=1)) | (values.low>values[['open','high','close']].min(axis=1))).any(): raise ValueError('Inconsistent OHLC')
    df[required[1:]]=values
    c=df.close
    x=pd.DataFrame(index=df.index)
    for period in (1,5,20): x[f'r{period}']=c.pct_change(period)*100
    x['vol20']=c.pct_change().rolling(20).std()*np.sqrt(252)*100
    for period in (20,50,200): x[f'sma{period}']=(c/c.rolling(period).mean()-1)*100
    x['range']=(df.high-df.low)/c*100
    tr=pd.concat([df.high-df.low,(df.high-c.shift()).abs(),(df.low-c.shift()).abs()],axis=1).max(axis=1)
    x['atr']=tr.rolling(14).mean()/c*100
    x['volume_ratio']=df.volume/df.volume.rolling(20).mean().replace(0,np.nan)
    delta=c.diff()
    up=delta.clip(lower=0).rolling(14).mean()
    down=(-delta.clip(upper=0)).rolling(14).mean()
    x['rsi']=100-100/(1+up/down.replace(0,1e-10))
    x['drawdown']=(c/c.rolling(60).max()-1)*100
    # Forecast change is measured from the observed decision close. Execution
    # evaluation separately uses next open, never a same-close fill.
    target=(c.shift(-horizon)/c-1)*100
    valid=np.isfinite(x).all(axis=1)
    indices=np.flatnonzero(valid)
    return x.loc[valid,FEATURES].to_numpy(float),target.loc[valid].to_numpy(float),df.loc[valid].reset_index(drop=True),indices


def classes(returns):
    return np.where(np.asarray(returns)<-.25,0,np.where(np.asarray(returns)>.25,2,1))


def splits(n,horizon,folds=3):
    """Every label ends strictly before the next partition's first decision."""
    if n<500: raise ValueError('At least 500 feature-complete sessions are required (about 700 raw sessions)')
    width=max(25,int(n*.08))
    start=n-folds*width
    for k in range(folds):
        test_start=start+k*width
        calibration_start=test_start-width
        weight_start=calibration_start-width
        train=np.arange(0,weight_start-horizon)
        weights=np.arange(weight_start,calibration_start-horizon)
        calibration=np.arange(calibration_start,test_start-horizon)
        test=np.arange(test_start,min(test_start+width,n),horizon)
        if len(train)<200 or len(calibration)<20: raise ValueError('Insufficient purged training/calibration data')
        yield train,weights,calibration,test


def temperature(probabilities,value):
    p=np.clip(np.asarray(probabilities,float),1e-8,1)
    logits=np.log(p)/value
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


def fit_temperature(probabilities,labels):
    # Fixed grid, calibration data only. No test outcomes enter this fit.
    grid=np.geomspace(.5,5,31)
    losses=[-np.log(temperature(probabilities,t)[np.arange(len(labels)),labels]).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def metrics(probabilities,returns,estimates,baseline):
    p=np.asarray(probabilities,float)
    y=classes(returns)
    onehot=np.eye(3)[y]
    base=np.tile(np.asarray(baseline,float),(len(y),1)) if np.asarray(baseline).ndim==1 else np.asarray(baseline,float)
    confidence=p.max(axis=1); predicted=p.argmax(axis=1)
    bins=[]
    for low in np.linspace(0,.9,10):
        mask=(confidence>=low)&(confidence<low+.1+1e-12)
        if mask.any(): bins.append(dict(low=float(low),n=int(mask.sum()),confidence=float(confidence[mask].mean()),accuracy=float((predicted[mask]==y[mask]).mean())))
    return dict(samples=len(y),brier=float(np.mean(np.sum((p-onehot)**2,axis=1))),baseline_brier=float(np.mean(np.sum((base-onehot)**2,axis=1))),
                log_loss=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-8,1)).mean()),accuracy=float((predicted==y).mean()),
                baseline_accuracy=float((base.argmax(axis=1)==y).mean()),mae_pct=float(np.abs(np.asarray(estimates)-returns).mean()),
                flat_mae_pct=float(np.abs(returns).mean()),ece=float(sum(b['n']*abs(b['confidence']-b['accuracy']) for b in bins)/len(y)),calibration_bins=bins)


def strategy_summary(rows):
    """Independent, nonoverlapping long trades selected by frozen probability gate."""
    selected=[r for r in rows if r['probabilities'][2]>=.65]
    if not selected: return dict(trades=0,net_mean_pct=None,net_edge_lower_pct=None,sharpe=None,max_drawdown_pct=None,reason='No qualifying out-of-sample paper longs')
    net=np.array([r['actual_return_pct']-r['cost_pct'] for r in selected])
    # Nonannualised trade Sharpe, not a claimed annual strategy return.
    equity=np.cumprod(1+net/100)
    draw=100*(equity/np.maximum.accumulate(np.r_[1.,equity])[1:]-1)
    rng=np.random.default_rng(712)
    # Moving-block bootstrap over successive trades, preserving short clusters.
    block=min(5,len(net));means=[]
    for _ in range(1000):
        sample=[]
        while len(sample)<len(net):
            begin=int(rng.integers(0,len(net)))
            sample.extend(net[(begin+np.arange(block))%len(net)])
        means.append(np.mean(sample[:len(net)]))
    return dict(trades=len(net),net_mean_pct=float(net.mean()),net_edge_lower_pct=float(np.quantile(means,.025)),
                sharpe=float(net.mean()/net.std(ddof=1)) if len(net)>1 and net.std(ddof=1)>0 else None,
                max_drawdown_pct=float(draw.min()),win_rate=float((net>0).mean()),annualised=False)


def psi(reference,current):
    reference,current=np.asarray(reference,float),np.asarray(current,float)
    if len(reference)<30 or len(current)<30: return None
    edges=np.unique(np.r_[-np.inf,np.quantile(reference,np.linspace(0,1,11))[1:-1],np.inf])
    p=np.maximum(np.histogram(reference,edges)[0]/len(reference),1e-5)
    q=np.maximum(np.histogram(current,edges)[0]/len(current),1e-5)
    return float(np.sum((q-p)*np.log(q/p)))
