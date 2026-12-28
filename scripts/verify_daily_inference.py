"""Check live input construction against saved frozen-session inputs; no forecasts written."""
from pathlib import Path
import sys,json,time
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
import pandas as pd
import numpy as np
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.daily.setup import configure,verify_frozen
from src.intelligence.daily.features import build,horizon_inputs
from src.intelligence.daily.calendar import load,IST
from src.intelligence.selective.models import AdaptiveMixture
from src.intelligence.data import MarketArchive
from src.intelligence.daily.evaluation import CachedArchive
from src.quant.control import runtime
m=configure();c,_=load(refresh=False);archive=CachedArchive(MarketArchive());market=pd.read_parquet(runtime()/'phase4/research_data/reference_nifty50.parquet');session=pd.Timestamp(market.iloc[-1].timestamp).tz_convert(IST).date();globals_={k:pd.read_parquet(runtime()/'phase3/research_data'/f'{k}.parquet') for k in ('us_ret1','us_ret5','vix_change')};f,health=build(archive,m['universe'],market,globals_,session,time.monotonic()+600);records=[]
for h in (1,3,5,10,20):
    inputs=horizon_inputs(f,h,c,session);model=AdaptiveMixture.load(Path(m['models'][str(h)]['report']['folder'])/'mixture');original=pd.read_parquet(runtime()/'phase4/snapshots'/(m['models'][str(h)]['report']['id']+'.parquet'));paired=inputs.merge(original,on=['instrument','origin_time','source_version'],suffixes=('_new','_old'),validate='one_to_one');names=model.models[0].names;errors={}
    for name in names:
        a=paired[name+'_new'].to_numpy(float);b=paired[name+'_old'].to_numpy(float);known=np.isfinite(a)&np.isfinite(b);difference=float(abs(a[known]-b[known]).max()) if known.any() else 0.;errors[name]=difference
    inference=model.predict(inputs);finite=bool(np.isfinite(inference[['p','expected_net','net_low','net_high']]).all().all());assert finite and len(paired)>500
    assert max(errors.values())<.0001,errors
    records.append(dict(horizon=h,scored=len(inputs),same_source_paired=len(paired),finite=finite,largest_feature_differences=sorted(errors.items(),key=lambda r:-r[1])[:8],maximum_absolute_feature_difference=max(errors.values())))
verify_frozen(m);atomic_json(home()/'setup/inference_verification.json',dict(records=records,quality=health,frozen_models_unchanged=True,forecasts_recorded=0,mode='Diagnostic on a past known source session; no forward ledger rows or model artifacts changed'))
print(json.dumps(records),flush=True)
