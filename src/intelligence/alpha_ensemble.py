"""Date-balanced, regime-adaptive weights fitted before probability calibration."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.special import ndtr
from src.intelligence.alpha_models import AlphaForecaster,ProbabilityCalibration
from src.intelligence.engine import write_json


class AdaptiveAlpha:
    def __init__(self,selection,horizon=1):self.selection=selection;self.horizon=horizon

    def fit(self,train,weight,calibration,conformal):
        kinds=list(dict.fromkeys([self.selection['kind'],'ridge','market_residual']));self.parts=[]
        for i,kind in enumerate(kinds):
            model=AlphaForecaster(kind,self.selection['parameters'],self.selection['features'],horizon=self.horizon).fit(train,fit_secondary=i==0)
            model.calibrate(calibration,conformal);self.parts.append(model)
        self.scale=float(train[f'label_return_{self.horizon}'].std());est=np.asarray([m.raw(weight).return_estimate for m in self.parts]);actual=weight[f'label_return_{self.horizon}'].to_numpy();self.weights={}
        regimes=['all','hmm_risk_off','hmm_risk_on','hmm_high_vol']
        for regime in regimes:
            mask=np.ones(len(weight),bool) if regime=='all' else weight[regime].to_numpy()>.5
            if mask.sum()<1000:continue
            # Each decision date contributes equally to the weight-fit loss.
            date_weight=1/weight.loc[mask].groupby('origin_time',observed=True).origin_time.transform('size').to_numpy()
            loss=np.average((est[:,mask]-actual[mask])**2,weights=date_weight,axis=1);w=1/np.maximum(loss,.01);self.weights[regime]=(w/w.sum()).tolist()
        raw=self.raw(calibration);self.up=ProbabilityCalibration().fit(ndtr(raw.return_estimate/max(self.scale,.2)),calibration[f'label_return_{self.horizon}']>0)
        c=self.raw(conformal);errors=np.abs(conformal[f'label_return_{self.horizon}'].to_numpy()-c.return_estimate);self.radius=float(np.quantile(errors,min(1,np.ceil((len(errors)+1)*.8)/len(errors)),method='higher'))
        return self

    def raw(self,frame):
        predictions=[m.predict(frame) for m in self.parts];mu=np.asarray([p.return_estimate for p in predictions]);w=np.broadcast_to(np.asarray(self.weights['all'])[:,None],mu.shape).copy()
        for regime in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
            if regime in self.weights:
                prob=np.nan_to_num(frame[regime].to_numpy(),nan=0.);w=w*(1-prob)+np.asarray(self.weights[regime])[:,None]*prob
        w/=w.sum(axis=0);r=predictions[0].copy();r['return_estimate']=(mu*w).sum(axis=0);r['disagreement']=np.std([p.p_up.to_numpy() for p in predictions],axis=0);r['ood']=np.asarray([p.ood for p in predictions]).any(axis=0)
        return r

    def predict(self,frame):
        r=self.raw(frame);r['p_up']=self.up.predict(ndtr(r.return_estimate/max(self.scale,.2)));r['return_low']=r.return_estimate-self.radius;r['return_high']=r.return_estimate+self.radius;return r

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        for i,m in enumerate(self.parts):m.save(folder/f'component_{i}')
        state=dict(selection=self.selection,horizon=self.horizon,parts=len(self.parts),weights=self.weights,scale=self.scale,radius=self.radius,up=self.up.state())
        write_json(folder/'ensemble_state.json',state)
        hashes={str(f.relative_to(folder)):hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob('*') if f.is_file() and f.name!='integrity.json'};write_json(folder/'integrity.json',hashes);return hashes

    @classmethod
    def load(cls,folder):
        folder=Path(folder).resolve();hashes=json.loads((folder/'integrity.json').read_text())
        for name,digest in hashes.items():
            f=(folder/name).resolve()
            if not f.is_relative_to(folder) or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:raise ValueError('Ensemble integrity check failed')
        s=json.loads((folder/'ensemble_state.json').read_text());obj=cls(s['selection'],s['horizon']);obj.parts=[AlphaForecaster.load(folder/f'component_{i}') for i in range(s['parts'])]
        for name in ('weights','scale','radius'):setattr(obj,name,s[name])
        obj.up=ProbabilityCalibration();obj.up.slope=s['up']['slope'];obj.up.intercept=s['up']['intercept'];return obj
