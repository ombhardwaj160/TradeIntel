"""Small optional neural research jobs with the same chronological gates."""
from datetime import datetime,timezone
import hashlib
from math import erf,sqrt
from pathlib import Path
import numpy as np
import pandas as pd
from src.quant.adapters import train_lstm,chronos_forecast,finbert
from src.quant.validation import dataset,splits,classes,fit_temperature,temperature,metrics
from src.quant.core import canonical,digest


def gaussian_probs(estimates,sigma):
    estimates=np.asarray(estimates,float)
    sigma=max(.1,float(sigma))
    cdf=lambda a:np.array([.5*(1+erf(float(v)/sqrt(2))) for v in a])
    down=cdf((-.25-estimates)/sigma);up=1-cdf((.25-estimates)/sigma)
    return np.column_stack([down,np.maximum(0,1-down-up),up])


def lstm_job(request):
    if not request.get('provenance',{}).get('verified'): raise ValueError('Verified non-synthetic source required')
    frame=pd.read_parquet(request['candles']).sort_values('timestamp').reset_index(drop=True)
    horizon=int(request.get('horizon',5));x,y,data,_=dataset(frame,horizon)
    n=int(np.isfinite(y).sum());rows=[];last=None
    for fold,(fit,weight,cal,test) in enumerate(splits(n,horizon)):
        calibration=np.r_[weight,cal]
        result=train_lstm(x,y,fit,calibration,np.r_[test,len(x)-1],epochs=8)
        w=result['calibration'][:len(weight)];c=result['calibration'][len(weight):]
        sigma=float(np.sqrt(np.mean((w-y[weight])**2)))
        temp=fit_temperature(gaussian_probs(c,sigma),classes(y[cal]))
        predictions=result['forecast'][:-1]
        p=temperature(gaussian_probs(predictions,sigma),temp)
        baseline=(np.bincount(classes(y[fit]),minlength=3)+.5)/(len(fit)+1.5)
        for j,index in enumerate(test): rows.append(dict(origin=str(data.iloc[index].timestamp),actual=float(y[index]),estimate=float(predictions[j]),probabilities=p[j].tolist(),baseline=baseline.tolist()))
        last=(result,sigma,temp)
    m=metrics([r['probabilities'] for r in rows],np.array([r['actual'] for r in rows]),[r['estimate'] for r in rows],[r['baseline'] for r in rows])
    result,sigma,temp=last
    current=float(result['forecast'][-1])
    report=dict(model='LSTM',architecture=result['architecture'],instrument=request['instrument'],data_asof=str(data.iloc[-1].timestamp),
                created_at=datetime.now(timezone.utc).isoformat(),horizon=horizon,metrics=m,estimate_pct=current,
                probabilities=temperature(gaussian_probs([current],sigma),temp)[0].tolist(),probability_order=['DOWN','FLAT','UP'],
                calibrated=True,validated_oos=False,decision='NO TRADE',rows=rows,reason='Research challenger; net-cost edge and corporate-action/universe provenance are not established',
                calibration='Weight-window residual scale, separate chronological temperature calibration')
    folder=Path(request['artifact_dir'])/('lstm_'+digest(report)[:20]);folder.mkdir(parents=True,exist_ok=False)
    from safetensors.torch import save_file
    save_file({k:v.contiguous() for k,v in result['model'].state_dict().items()},str(folder/'weights.safetensors'))
    (folder/'report.json').write_text(canonical(report),encoding='utf-8')
    return report


def chronos_job(request):
    frame=pd.read_parquet(request['candles']).sort_values('timestamp').reset_index(drop=True)
    if not request.get('provenance',{}).get('verified'): raise ValueError('Verified non-synthetic source required')
    result=chronos_forecast(frame.close,int(request.get('horizon',5)),request['model_folder'])
    result.update(instrument=request['instrument'],data_asof=str(frame.iloc[-1].timestamp),model_folder=request['model_folder'])
    result.update(created_at=datetime.now(timezone.utc).isoformat(),horizon=int(request.get('horizon',5)))
    folder=Path(request['artifact_dir'])/('chronos_'+digest(result)[:20]);folder.mkdir(parents=True,exist_ok=False)
    (folder/'report.json').write_text(canonical(result),encoding='utf-8')
    return result
