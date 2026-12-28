"""Optional library bridges. Importing this module never downloads model weights."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.quant.core import canonical, instant


def export_qlib(frame,instrument,folder,factors=None):
    """Write Qlib's documented calendar/instrument/float32 feature layout.

    A raw export is useful for interoperability, but must never masquerade as
    corporate-action-adjusted data. No fabricated factor=1 is written.
    """
    if not re.fullmatch(r'(NSE|BSE):[A-Z0-9&_.-]{1,40}',instrument): raise ValueError('Invalid Indian instrument ID')
    if len(frame)==0 or frame.timestamp.duplicated().any(): raise ValueError('Unique candles required')
    frame=frame.sort_values('timestamp').copy()
    dates=pd.to_datetime(frame.timestamp,utc=True).dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m-%d')
    if dates.duplicated().any(): raise ValueError('Qlib daily adapter accepts one bar per Indian session')
    folder=Path(folder)
    if folder.exists() and any(folder.iterdir()): raise ValueError('Use a new export directory; do not overwrite another calendar')
    for p in ('calendars','instruments',f'features/{instrument.replace(":","_").lower()}'): (folder/p).mkdir(parents=True,exist_ok=True)
    (folder/'calendars/day.txt').write_text('\n'.join(dates)+'\n',encoding='utf-8')
    safe=instrument.replace(':','_').lower()
    (folder/'instruments/all.txt').write_text(f'{safe}\t{dates.iloc[0]}\t{dates.iloc[-1]}\n',encoding='utf-8')
    for key in ('open','high','low','close','volume'):
        values=np.asarray(frame[key],dtype='<f4')
        if not np.isfinite(values).all() or (values<0).any() or (key!='volume' and (values==0).any()): raise ValueError('Invalid Qlib price/volume')
        np.r_[np.float32(0),values].astype('<f4').tofile(folder/f'features/{safe}/{key}.day.bin')
    if factors is not None:
        if len(factors)!=len(frame) or not np.isfinite(factors).all() or (np.asarray(factors)<=0).any(): raise ValueError('Verified positive factor for every session required')
        np.r_[np.float32(0),np.asarray(factors,dtype='<f4')].astype('<f4').tofile(folder/f'features/{safe}/factor.day.bin')
    report=dict(instrument=instrument,timezone='Asia/Kolkata',currency='INR',bars=len(frame),factor_available=factors is not None,
                adjusted=factors is not None,universe_history_verified=False,qualified_for_backtest=False,
                reason='Supply verified point-in-time corporate actions and membership before a qualified universe backtest')
    (folder/'indian_adapter.json').write_text(canonical(report),encoding='utf-8')
    return report


def qlib_readback(folder,instrument):
    """Data-only bridge: upstream has no native Indian region profile.

    Use its neutral unit-lot provider profile with explicit overrides. The
    exported calendar remains Indian. Qlib's US/CN simulator is not used.
    """
    import qlib
    from qlib.data import D
    qlib.init(provider_uri=str(Path(folder).resolve()),region='us',trade_unit=1,limit_threshold=None,
              expression_cache=None,dataset_cache=None,kernels=1,
              exp_manager={'class':'MLflowExpManager','module_path':'qlib.workflow.expm',
                           'kwargs':{'uri':(Path(folder).resolve()/'mlruns').as_uri(),'default_exp_name':'IndianDataReadback'}})
    return D.features([instrument.replace(':','_').lower()],['$close','$volume'],freq='day')


def finbert(headlines,model_folder,at,noncommercial=False):
    """Use a pre-provisioned local safetensors model; no automatic licence consent."""
    if not noncommercial: raise ValueError('ProsusAI weights require noncommercial use; no weights are bundled')
    folder=Path(model_folder)
    if not list(folder.glob('*.safetensors')): raise ValueError('Local FinBERT safetensors weights are missing')
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    import torch
    torch.set_num_threads(2)
    valid=[h for h in headlines if h.get('source') and h.get('text') and instant(h['published_at'])<=instant(at) and instant(h['known_at'])<=instant(at)]
    if not valid: return dict(available=False,reason='No sourced headlines known at the decision time')
    # Local verified folder only (no remote Hub downloads).
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)  # nosec B615
    model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True)  # nosec B615
    model=model.eval()
    results=[]
    for h in valid[:32]:
        tokens=tokenizer(h['text'][:4000],return_tensors='pt',truncation=True,max_length=256)
        with torch.inference_mode(): p=model(**tokens).logits.softmax(-1)[0].tolist()
        results.append(dict(source=h['source'],published_at=h['published_at'],scores={model.config.id2label[i]:v for i,v in enumerate(p)}))
    return dict(available=True,headlines=results,model='ProsusAI/finbert',licence='CC-BY-NC-SA-4.0; noncommercial',note='Sentiment scores are text classification scores, not stock-up probabilities')


def chronos_forecast(closes,horizon,model_folder):
    """A local pinned Chronos-Bolt Tiny model, with no claimed market calibration."""
    folder=Path(model_folder)
    if not list(folder.glob('*.safetensors')): raise ValueError('Pinned local Chronos-Bolt Tiny safetensors weights missing')
    from chronos import BaseChronosPipeline
    import torch
    torch.set_num_threads(2)
    pipeline=BaseChronosPipeline.from_pretrained(str(folder),device_map='cpu',torch_dtype=torch.float32,local_files_only=True)
    values=np.asarray(closes,float)
    if len(values)<256 or not np.isfinite(values).all() or (values<=0).any(): raise ValueError('256 positive observed closes required')
    with torch.inference_mode():
        quantiles,mean=pipeline.predict_quantiles(torch.tensor(values[-512:],dtype=torch.float32),prediction_length=int(horizon),quantile_levels=[.1,.5,.9])
    q=np.asarray(quantiles)[0,-1].tolist()
    return dict(model='Chronos-Bolt Tiny',quantiles_10_50_90=q,estimate_pct=100*(q[1]/values[-1]-1),
                probabilities=None,calibrated=False,validated_oos=False,decision='NO TRADE',
                reason='Pretraining overlap/cutoff and Indian out-of-sample probability calibration are not established')


def train_lstm(x,y,fit,cal,test,epochs=8):
    """Small CPU LSTM with trailing 20-feature sequences, train-only scaling.

    Returns observed holdout predictions; callers must evaluate/calibrate them.
    This function never promotes a model or invents direction probabilities.
    """
    import torch
    from torch import nn
    torch.set_num_threads(2);torch.manual_seed(17)
    seq=20
    if len(fit)<200 or min(cal[0],test[0])<seq: raise ValueError('Insufficient LSTM partitions')
    center=x[fit].mean(axis=0);scale=np.maximum(x[fit].std(axis=0),1e-6)
    scaled=(x-center)/scale
    def batches(indices):
        indices=indices[indices>=seq-1]
        return torch.tensor(np.stack([scaled[i-seq+1:i+1] for i in indices]),dtype=torch.float32),torch.tensor(y[indices,None],dtype=torch.float32)
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.rnn=nn.LSTM(x.shape[1],32,batch_first=True);self.head=nn.Linear(32,1)
        def forward(self,values): return self.head(self.rnn(values)[0][:,-1])
    model=Net();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    a,b=batches(np.asarray(fit))
    for _ in range(min(12,max(1,int(epochs)))):
        model.train()
        for start in range(0,len(a),64):
            optimizer.zero_grad();loss=nn.functional.huber_loss(model(a[start:start+64]),b[start:start+64]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    model.eval()
    with torch.inference_mode():
        calibration=model(batches(np.asarray(cal))[0]).numpy().ravel()
        forecast=model(batches(np.asarray(test))[0]).numpy().ravel()
    return dict(model=model,calibration=calibration,forecast=forecast,center=center,scale=scale,architecture='20 trailing sessions / 32 hidden units / CPU / Huber loss')


def rd_agent_task(instrument,data_hash,objective='Minimise development Brier score'):
    return dict(schema=1,framework='microsoft/RD-Agent',instrument=instrument,data_sha256=data_hash,objective=objective,
                status='Export only; no generated code executed in the desktop app',
                constraints=dict(paper_only=True,threads=2,max_ram_gb=6,max_trials=10,allow_network=False,read_only_data=True,
                                 broker_credentials=False,final_test_access=False,auto_promotion=False),
                prerequisites=['Isolated WSL2/Linux container','Reviewed pinned RD-Agent environment','Local or explicitly configured LLM/embedding service','No Docker socket or host credentials inside experiment'],
                output_contract=['parameters','development_metrics','code_diff','data_hash','trial_log'])
