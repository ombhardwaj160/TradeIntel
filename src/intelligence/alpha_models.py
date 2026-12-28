"""Versioned stock-relative challengers with native, integrity-checked state."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import ndtr,expit,logit
from sklearn.linear_model import Ridge,BayesianRidge,LogisticRegression
from src.intelligence.alpha_features import ALPHA,COMMON,FEATURES
from src.intelligence.models import OOD
from src.intelligence.labels import sample_uniqueness
from src.intelligence.validation import BinaryCalibration


PARAMETERS=dict(n_estimators=160,max_depth=4,num_leaves=15,min_child_samples=80,learning_rate=.04,n_jobs=2,random_state=37,verbosity=-1,reg_lambda=2.)
KINDS=('mean','ridge','bayesian_residual','lgb_raw','lgb_scaled','market_residual','sector_residual','regime_moe')


def honest_weights(frame):
    uniqueness=sample_uniqueness(frame).to_numpy()
    uniqueness=np.where(uniqueness>0,uniqueness,1.)
    count=frame.groupby('origin_time',observed=True).origin_time.transform('size').to_numpy()
    w=uniqueness/np.sqrt(np.maximum(count,50));w/=max(w.mean(),1e-9)
    w=np.clip(w,.2,5.)
    return w/w.mean()


class FeatureSchema:
    def fit(self,frame,names):
        self.names=list(names);a=frame[self.names].to_numpy(float)
        self.median=np.nanmedian(a,axis=0);self.median=np.nan_to_num(self.median)
        self.scale=np.nanquantile(a,.75,axis=0)-np.nanquantile(a,.25,axis=0);self.scale=np.maximum(np.nan_to_num(self.scale,nan=1.),.001)
        self.reference_missing=np.mean(~np.isfinite(a),axis=0)
        return self
    def transform(self,frame):
        missing=set(self.names)-set(frame)
        if missing:raise ValueError('Training/inference feature schema mismatch: '+','.join(sorted(missing)))
        if frame.columns.duplicated().any():raise ValueError('Duplicate inference feature names')
        a=frame[self.names].to_numpy(float);a=np.where(np.isfinite(a),a,self.median)
        return np.clip((a-self.median)/self.scale,-12,12).astype('float32')
    def state(self):return dict(names=self.names,median=self.median.tolist(),scale=self.scale.tolist(),reference_missing=self.reference_missing.tolist())
    @classmethod
    def load(cls,state):
        obj=cls();obj.names=state['names']
        for key in ('median','scale','reference_missing'):setattr(obj,key,np.asarray(state[key],float))
        return obj


@dataclass
class LinearState:
    coef: np.ndarray
    intercept: float
    covariance: object=None
    noise_precision: object=None
    def predict(self,x):return x@self.coef+self.intercept
    def uncertainty(self,x):
        if self.covariance is None:return np.full(len(x),np.nan)
        return np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',x,self.covariance,x)+1/self.noise_precision))
    def state(self):return dict(coef=self.coef.tolist(),intercept=self.intercept,covariance=self.covariance.tolist() if self.covariance is not None else None,noise_precision=self.noise_precision)
    @classmethod
    def load(cls,r):return cls(np.asarray(r['coef']),r['intercept'],np.asarray(r['covariance']) if r['covariance'] is not None else None,r['noise_precision'])


class ProbabilityCalibration:
    def fit(self,p,y):
        a=np.clip(np.asarray(p),1e-6,1-1e-6);y=np.asarray(y,int)
        if len(y)<100 or len(np.unique(y))<2:raise ValueError('Calibration requires 100 chronological outcomes and both classes')
        model=LogisticRegression(C=.1,max_iter=200,random_state=37).fit(logit(a).reshape(-1,1),y)
        self.slope=float(model.coef_[0,0]);self.intercept=float(model.intercept_[0]);return self
    def predict(self,p):return expit(self.slope*logit(np.clip(np.asarray(p),1e-6,1-1e-6))+self.intercept)
    def state(self):return dict(slope=self.slope,intercept=self.intercept,method='Regularised Platt calibration on a separate chronological interval')


class AlphaForecaster:
    def __init__(self,kind='market_residual',parameters=None,features=None,horizon=1):
        if kind not in KINDS:raise ValueError('Unreviewed model kind')
        if horizon not in (1,5,20):raise ValueError('Unsupported daily horizon')
        self.horizon=horizon
        self.kind=kind;self.parameters=dict(PARAMETERS,**(parameters or {}));self.requested_features=features

    def fit(self,frame,fit_secondary=True):
        from lightgbm import LGBMRegressor,LGBMClassifier
        names=self.requested_features or [f for f in FEATURES if f in frame and frame[f].notna().mean()>.5 and frame[f].nunique()>2]
        if set(names)-set(FEATURES):raise ValueError('Unreviewed or future outcome feature requested')
        if not names:raise ValueError('No informative observed training features')
        self.schema=FeatureSchema().fit(frame,names);x=self.schema.transform(frame);self.alpha_indices=[i for i,f in enumerate(names) if f in ALPHA];self.common_indices=[i for i,f in enumerate(names) if f in COMMON]
        if not self.alpha_indices:raise ValueError('No stock-varying features available')
        self.models={};self.linear={};w=honest_weights(frame);y=frame[f'label_return_{self.horizon}'].to_numpy(float);vol=np.maximum(frame.vol20.to_numpy(float)*np.sqrt(self.horizon),.2)
        market=frame[f'label_market_{self.horizon}'].to_numpy(float);self.market_mean=float(frame.drop_duplicates('origin_time')[f'label_market_{self.horizon}'].mean());self.training_frequency=float(np.mean(y>0))
        self.return_mean=float(np.average(y,weights=w));self.scale_return=float(np.sqrt(np.average((y-self.return_mean)**2,weights=w)))
        self.training_features=names;self.fit_stocks=int(frame.instrument.nunique());self.fit_rows=len(frame)
        residual=(y-market)/vol
        self.offset_mode='none';self.normalised=False
        if self.kind=='mean':self.return_mean=float(np.average(y,weights=w))
        elif self.kind in ('ridge','bayesian_residual'):
            is_bayes=self.kind=='bayesian_residual';indices=self.alpha_indices if is_bayes else list(range(x.shape[1]));target=residual if is_bayes else y
            learner=BayesianRidge(max_iter=200) if is_bayes else Ridge(alpha=100.)
            learner.fit(x[:,indices],target,sample_weight=w)
            self.linear['return']=LinearState(learner.coef_.astype(float),float(learner.intercept_),learner.sigma_.astype(float) if is_bayes else None,float(learner.alpha_) if is_bayes else None)
            self.return_indices=indices;self.normalised=is_bayes;self.offset_mode='market' if is_bayes else 'none'
        else:
            indices=self.alpha_indices if self.kind in ('market_residual','sector_residual','regime_moe') else list(range(x.shape[1]));self.return_indices=indices
            self.normalised=self.kind!='lgb_raw';target=y if self.kind=='lgb_raw' else y/vol
            if self.kind in ('market_residual','regime_moe'):target=residual;self.offset_mode='market'
            if self.kind=='sector_residual':
                sector=frame[f'label_sector_{self.horizon}'].to_numpy(float);target=np.where(np.isfinite(sector),(y-sector)/vol,residual);self.offset_mode='sector'
                known=np.isfinite(sector)
                if known.sum()>1000:
                    self.models['sector']=LGBMRegressor(**self.parameters,objective='regression').fit(x[known],((sector-market)/vol)[known],sample_weight=w[known]).booster_
            self.models['return']=LGBMRegressor(**self.parameters,objective='regression').fit(x[:,indices],target,sample_weight=w).booster_
            if self.kind=='regime_moe':
                for regime in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
                    mask=frame[regime].to_numpy()>.5
                    if mask.sum()>=5000:self.models[regime]=LGBMRegressor(**dict(self.parameters,n_estimators=max(80,self.parameters['n_estimators']//2)),objective='regression').fit(x[mask][:,indices],target[mask],sample_weight=w[mask]).booster_
        self.ood=OOD().fit(x);fit_secondary=fit_secondary and self.horizon==1;self.secondary=bool(fit_secondary)
        if fit_secondary:
            valid=frame.target_before_stop.notna().to_numpy()&frame.net_return_pct.notna().to_numpy()
            if valid.sum()<100:raise ValueError('Insufficient executable outcomes for calibrated barrier/net heads')
            for name,label in [('target',frame.target_before_stop),('profit',frame.meta_profitable)]:
                mask=valid&label.notna().to_numpy()
                if mask.sum()<100 or label[mask].nunique()!=2:raise ValueError('Insufficient binary outcomes for '+name+' head')
                self.models[name]=LGBMClassifier(**self.parameters).fit(x[mask],label[mask].to_numpy(int),sample_weight=w[mask]).booster_
                setattr(self,name+'_frequency',float(label[mask].mean()) if mask.any() else None)
            if valid.sum()>=100:
                target=frame.net_return_pct.to_numpy(float)/vol
                self.models['net']=LGBMRegressor(**self.parameters,objective='regression').fit(x[valid],target[valid],sample_weight=w[valid]).booster_
                for q in (.1,.5,.9):self.models['net_q_'+str(q)]=LGBMRegressor(**self.parameters,objective='quantile',alpha=q).fit(x[valid],target[valid],sample_weight=w[valid]).booster_
        return self

    def raw(self,frame):
        x=self.schema.transform(frame);vol=np.maximum(frame.vol20.to_numpy(float)*np.sqrt(self.horizon),.2)
        if self.kind=='mean':mu=np.full(len(frame),self.return_mean);uncertainty=np.full(len(frame),self.scale_return)
        else:
            indices=self.return_indices;learner=self.linear.get('return',self.models.get('return'));mu=learner.predict(x[:,indices]);uncertainty=learner.uncertainty(x[:,indices]) if isinstance(learner,LinearState) else np.full(len(x),np.nan)
            if self.kind=='regime_moe':
                branches=[];weights=[]
                for name in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
                    branches.append(self.models[name].predict(x[:,indices]) if name in self.models else mu);weights.append(np.nan_to_num(frame[name].to_numpy(float),nan=1/3))
                weights=np.asarray(weights);weights/=np.maximum(weights.sum(axis=0),1e-9);mu=np.sum(np.asarray(branches)*weights,axis=0)
            if self.normalised:mu=mu*vol;uncertainty=uncertainty*vol
            if self.offset_mode in ('market','sector'):mu+=self.market_mean
            if self.offset_mode=='sector' and 'sector' in self.models:mu+=self.models['sector'].predict(x)*vol
        distance,ood=self.ood.score(x)
        ood|=frame[self.schema.names].isna().mean(axis=1).to_numpy()>.2
        result=dict(return_estimate=mu,p_up_raw=ndtr(mu/max(self.scale_return,.2)),bayesian_predictive_std=uncertainty,ood=ood,ood_distance=distance)
        if self.secondary:
            for name in ('target','profit'):
                result['p_'+name+'_raw']=self.models[name].predict(x) if name in self.models else np.full(len(x),np.nan)
            if 'net' in self.models:
                result['net_estimate']=self.models['net'].predict(x)*vol
                q=np.sort(np.asarray([self.models['net_q_'+str(q)].predict(x)*vol for q in (.1,.5,.9)]),axis=0);result.update(net_low_raw=q[0],net_median=q[1],net_high_raw=q[2])
        return pd.DataFrame(result,index=frame.index)

    def calibrate(self,calibration,conformal):
        raw=self.raw(calibration);self.calibrators={};self.radius=0.;self.conformal_return=0.
        self.calibrators['up']=ProbabilityCalibration().fit(raw.p_up_raw,calibration[f'label_return_{self.horizon}'].to_numpy()>0)
        if self.secondary:
            for name,label in [('target',calibration.target_before_stop),('profit',calibration.meta_profitable)]:
                mask=label.notna()&calibration.net_return_pct.notna()
                if mask.sum()>=100 and label[mask].nunique()==2:self.calibrators[name]=ProbabilityCalibration().fit(raw.loc[mask,'p_'+name+'_raw'],label[mask])
        c=self.raw(conformal);scores=np.abs(conformal[f'label_return_{self.horizon}'].to_numpy()-c.return_estimate)
        self.conformal_return=float(np.quantile(scores,min(1,np.ceil((len(scores)+1)*.8)/len(scores)),method='higher'))
        if self.secondary and 'net_low_raw' in c:
            mask=conformal.net_return_pct.notna();scores=np.maximum.reduce([c.loc[mask,'net_low_raw']-conformal.loc[mask,'net_return_pct'],conformal.loc[mask,'net_return_pct']-c.loc[mask,'net_high_raw'],np.zeros(mask.sum())])
            if len(scores)>=100:self.radius=float(np.quantile(scores,min(1,np.ceil((len(scores)+1)*.8)/len(scores)),method='higher'))
        return self

    def predict(self,frame):
        r=self.raw(frame)
        for name,cal in self.calibrators.items():r['p_'+name]=cal.predict(r['p_'+name+'_raw'])
        r['return_low']=r.return_estimate-self.conformal_return;r['return_high']=r.return_estimate+self.conformal_return
        if 'net_low_raw' in r:r['net_low']=r.net_low_raw-self.radius;r['net_high']=r.net_high_raw+self.radius
        return r

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);files={}
        for name,model in self.models.items():
            p=folder/(name+'.txt');model.save_model(str(p));files[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        state=dict(schema=3,kind=self.kind,horizon=self.horizon,parameters=self.parameters,processor=self.schema.state(),alpha_indices=self.alpha_indices,common_indices=self.common_indices,return_indices=getattr(self,'return_indices',None),normalised=self.normalised,offset_mode=self.offset_mode,market_mean=self.market_mean,return_mean=self.return_mean,scale_return=self.scale_return,fit_stocks=self.fit_stocks,fit_rows=self.fit_rows,training_frequency=self.training_frequency,secondary=self.secondary,target_frequency=getattr(self,'target_frequency',None),profit_frequency=getattr(self,'profit_frequency',None),linear={k:v.state() for k,v in self.linear.items()},calibrators={k:v.state() for k,v in self.calibrators.items()},radius=self.radius,conformal_return=self.conformal_return,ood=self.ood.state(),files=files)
        p=folder/'alpha_state.json';p.write_text(json.dumps(state,indent=2,allow_nan=False),encoding='utf-8');return state

    @classmethod
    def load(cls,folder):
        import lightgbm as lgb
        folder=Path(folder).resolve();s=json.loads((folder/'alpha_state.json').read_text(encoding='utf-8'));obj=cls(s['kind'],s['parameters'],horizon=s['horizon']);obj.schema=FeatureSchema.load(s['processor']);obj.models={}
        for name,digest in s['files'].items():
            p=(folder/name).resolve()
            if p.parent!=folder or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Challenger integrity check failed')
            obj.models[p.stem]=lgb.Booster(model_file=str(p))
        for key in ('alpha_indices','common_indices','return_indices','normalised','offset_mode','market_mean','return_mean','scale_return','fit_stocks','fit_rows','training_frequency','secondary','target_frequency','profit_frequency','radius','conformal_return'):setattr(obj,key,s[key])
        obj.linear={k:LinearState.load(v) for k,v in s['linear'].items()};obj.calibrators={}
        for name,value in s['calibrators'].items():
            c=ProbabilityCalibration();c.slope=value['slope'];c.intercept=value['intercept'];obj.calibrators[name]=c
        obj.ood=OOD()
        for key,value in s['ood'].items():setattr(obj.ood,key,np.asarray(value) if isinstance(value,list) else value)
        return obj
