"""Direct event classifiers, native state, calibrated mixtures and net uncertainty."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from src.intelligence.alpha_models import FeatureSchema,ProbabilityCalibration
from src.intelligence.models import OOD
from src.intelligence.selective.features import FEATURES
from src.intelligence.engine import write_json

FAMILIES=('statistical','lightgbm','xgboost','catboost')


def training_weights(frame):
    counts=frame.groupby('origin_time',observed=True).origin_time.transform('size').to_numpy();w=1/np.sqrt(np.maximum(counts,50));w/=w.mean();return np.clip(w,.5,2.)


class ProbabilityModel:
    def __init__(self,family='lightgbm',parameters=None,names=None,horizon=1):
        if family not in FAMILIES:raise ValueError('Unreviewed classifier family')
        self.family=family;self.parameters=parameters or {};self.names=names;self.horizon=horizon

    def fit(self,frame,y,fit_net=False):
        y=np.asarray(y,float);valid=np.isfinite(y)
        if not np.isin(y[valid],[0,1]).all():raise ValueError('Binary outcomes required')
        f=frame.loc[valid];y=y[valid].astype(int)
        if len(y)<500 or len(np.unique(y))!=2 or min(np.bincount(y,minlength=2))<30:raise ValueError('Insufficient observed positive/negative training outcomes')
        if not np.isin(y,[0,1]).all():raise ValueError('Binary outcomes required')
        self.names=self.names or [n for n in FEATURES if f[n].notna().mean()>.5 and f[n].nunique()>2]
        if not self.names or set(self.names)-set(FEATURES):raise ValueError('Unreviewed or future outcome feature requested')
        self.schema=FeatureSchema().fit(f,self.names);x=self.schema.transform(f);w=training_weights(f);self.frequency=float(np.average(y,weights=w));self.fit_rows=len(f);self.fit_dates=int(f.origin_time.nunique());self.net_models={};params=self.parameters
        if self.family=='statistical':
            learner=LogisticRegression(C=.1,max_iter=200,random_state=47).fit(x,y,sample_weight=w);self.linear=dict(coef=learner.coef_[0].tolist(),intercept=float(learner.intercept_[0]))
        elif self.family=='lightgbm':
            from lightgbm import LGBMClassifier
            self.model=LGBMClassifier(**dict(params,verbosity=-1,random_state=47)).fit(x,y,sample_weight=w).booster_
        elif self.family=='xgboost':
            from xgboost import XGBClassifier
            learner=XGBClassifier(n_estimators=params.get('n_estimators',120),max_depth=4,learning_rate=.04,min_child_weight=20,reg_lambda=4.,subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=47,eval_metric='logloss',tree_method='hist').fit(x,y,sample_weight=w);self.model=learner.get_booster()
        else:
            from catboost import CatBoostClassifier
            self.model=CatBoostClassifier(iterations=params.get('n_estimators',120),depth=4,learning_rate=.04,l2_leaf_reg=4.,thread_count=2,random_seed=47,loss_function='Logloss',verbose=False,allow_writing_files=False).fit(x,y,sample_weight=w)
        self.ood=OOD().fit(x);self.calibrator=None;self.conformal_score=None;self.net_radius=None
        if fit_net:
            from lightgbm import LGBMRegressor
            scale=np.maximum(f.vol20.to_numpy(float)*np.sqrt(self.horizon),.2);net=f.net_return_pct.to_numpy(float);known=np.isfinite(net)
            for key,objective,alpha in [('mean','regression',None),('low','quantile',.1),('high','quantile',.9)]:
                kwargs=dict(params,verbosity=-1,random_state=47,objective=objective)
                if alpha is not None:kwargs['alpha']=alpha
                self.net_models[key]=LGBMRegressor(**kwargs).fit(x[known],net[known]/scale[known],sample_weight=w[known]).booster_
        return self

    def raw(self,frame):
        x=self.schema.transform(frame)
        if self.family=='statistical':p=expit(x@np.asarray(self.linear['coef'])+self.linear['intercept'])
        elif self.family=='xgboost':
            import xgboost as xgb
            p=self.model.predict(xgb.DMatrix(x))
        elif self.family=='catboost':p=self.model.predict_proba(x)[:,1]
        else:p=self.model.predict(x)
        return np.asarray(p,float)

    def calibrate(self,calibration,y,conformal=None,conformal_y=None):
        y=np.asarray(y,float);valid=np.isfinite(y)
        self.calibrator=ProbabilityCalibration().fit(self.raw(calibration.loc[valid]),y[valid])
        if conformal is not None:
            yy=np.asarray(conformal_y,float);valid=np.isfinite(yy);p=self.predict(conformal.loc[valid]).p.to_numpy();score=np.where(yy[valid]>0,1-p,p)
            if len(score)<100:raise ValueError('Insufficient separate conformal outcomes')
            self.conformal_score=float(np.quantile(score,min(1,np.ceil((len(score)+1)*.9)/len(score)),method='higher'))
            if self.net_models:
                r=self.predict(conformal);known=conformal.net_return_pct.notna();score=np.maximum.reduce([r.loc[known,'net_low_raw'].to_numpy()-conformal.loc[known,'net_return_pct'].to_numpy(),conformal.loc[known,'net_return_pct'].to_numpy()-r.loc[known,'net_high_raw'].to_numpy(),np.zeros(known.sum())]);self.net_radius=float(np.quantile(score,min(1,np.ceil((len(score)+1)*.8)/len(score)),method='higher'))
        return self

    def predict(self,frame):
        raw=self.raw(frame);p=self.calibrator.predict(raw) if self.calibrator is not None else raw;x=self.schema.transform(frame);distance,ood=self.ood.score(x);ood|=frame[self.names].isna().mean(axis=1).to_numpy()>.2
        result=pd.DataFrame(dict(raw_p=raw,p=p,ood=ood,ood_distance=distance),index=frame.index)
        if self.conformal_score is not None:result['positive_set']=1-p<=self.conformal_score;result['negative_set']=p<=self.conformal_score
        if self.net_models:
            scale=np.maximum(frame.vol20.to_numpy(float)*np.sqrt(self.horizon),.2);lo=self.net_models['low'].predict(x)*scale;hi=self.net_models['high'].predict(x)*scale;result['expected_net']=self.net_models['mean'].predict(x)*scale;result['net_low_raw']=np.minimum(lo,hi);result['net_high_raw']=np.maximum(lo,hi);result['net_low']=result.net_low_raw-(self.net_radius or 0);result['net_high']=result.net_high_raw+(self.net_radius or 0)
        return result

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);state=dict(family=self.family,parameters=self.parameters,horizon=self.horizon,processor=self.schema.state(),frequency=self.frequency,fit_rows=self.fit_rows,fit_dates=self.fit_dates,calibrator=self.calibrator.state() if self.calibrator else None,conformal_score=self.conformal_score,net_radius=self.net_radius,ood=self.ood.state(),net_models=list(self.net_models))
        if self.family=='statistical':state['linear']=self.linear
        elif self.family=='xgboost':self.model.save_model(folder/'classifier.ubj')
        elif self.family=='catboost':self.model.save_model(str(folder/'classifier.cbm'))
        else:self.model.save_model(str(folder/'classifier.txt'))
        for key,model in self.net_models.items():model.save_model(str(folder/(key+'.txt')))
        write_json(folder/'state.json',state);hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file() and p.name!='integrity.json'};write_json(folder/'integrity.json',hashes)

    @classmethod
    def load(cls,folder):
        folder=Path(folder).resolve();hashes=json.loads((folder/'integrity.json').read_text())
        for name,digest in hashes.items():
            p=(folder/name).resolve()
            if p.parent!=folder or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Classifier integrity check failed')
        s=json.loads((folder/'state.json').read_text());obj=cls(s['family'],s['parameters'],s['processor']['names'],s['horizon']);obj.schema=FeatureSchema.load(s['processor'])
        for name in ('frequency','fit_rows','fit_dates','conformal_score','net_radius'):setattr(obj,name,s[name])
        if obj.family=='statistical':obj.linear=s['linear']
        elif obj.family=='xgboost':
            import xgboost as xgb
            obj.model=xgb.Booster();obj.model.load_model(folder/'classifier.ubj')
        elif obj.family=='catboost':
            from catboost import CatBoostClassifier
            obj.model=CatBoostClassifier();obj.model.load_model(str(folder/'classifier.cbm'))
        else:
            import lightgbm as lgb
            obj.model=lgb.Booster(model_file=str(folder/'classifier.txt'))
        import lightgbm as lgb
        obj.net_models={key:lgb.Booster(model_file=str(folder/(key+'.txt'))) for key in s['net_models']};obj.calibrator=None
        if s['calibrator']:
            obj.calibrator=ProbabilityCalibration();obj.calibrator.slope=s['calibrator']['slope'];obj.calibrator.intercept=s['calibrator']['intercept']
        obj.ood=OOD()
        for key,value in s['ood'].items():setattr(obj.ood,key,np.asarray(value) if isinstance(value,list) else value)
        return obj


class AdaptiveMixture:
    def __init__(self,models):self.models=models;self.weights={};self.calibrator=None;self.conformal_score=None

    def fit_weights(self,frame,y):
        yy=np.asarray(y,float);valid=np.isfinite(yy);f=frame.loc[valid];truth=yy[valid];raw=np.clip(np.asarray([m.raw(f) for m in self.models]),1e-6,1-1e-6)
        with np.errstate(invalid='ignore',divide='ignore'):corr=np.corrcoef(raw)
        self.correlations=[[float(v) if np.isfinite(v) else None for v in row] for row in corr]
        for regime in ('all','hmm_risk_off','hmm_risk_on','hmm_high_vol'):
            mask=np.ones(len(f),bool) if regime=='all' else f[regime].to_numpy()>.5
            if mask.sum()<100 or f.loc[mask,'origin_time'].nunique()<30:continue
            date_weight=1/f.loc[mask].groupby('origin_time',observed=True).origin_time.transform('size').to_numpy();loss=np.average(-(truth[mask]*np.log(raw[:,mask])+(1-truth[mask])*np.log1p(-raw[:,mask])),weights=date_weight,axis=1);w=np.exp(-(loss-loss.min())/.2);w/=w.sum();w=.5*w+.5/len(w);self.weights[regime]=w.tolist()
        if 'all' not in self.weights:raise ValueError('Insufficient separate weighting outcomes')
        return self

    def raw(self,frame):
        raw=np.asarray([m.raw(frame) for m in self.models]);w=np.broadcast_to(np.asarray(self.weights['all'])[:,None],raw.shape).copy()
        for name in ('hmm_risk_off','hmm_risk_on','hmm_high_vol'):
            if name in self.weights:
                p=np.nan_to_num(frame[name].to_numpy(),nan=0.);w=w*(1-p)+np.asarray(self.weights[name])[:,None]*p
        w/=w.sum(axis=0);return np.sum(w*raw,axis=0),raw.std(axis=0)

    def calibrate(self,frame,y,conformal,conformal_y):
        y=np.asarray(y,float);known=np.isfinite(y);self.calibrator=ProbabilityCalibration().fit(self.raw(frame.loc[known])[0],y[known]);yy=np.asarray(conformal_y,float);known=np.isfinite(yy);p=self.calibrator.predict(self.raw(conformal.loc[known])[0]);score=np.where(yy[known]>0,1-p,p);self.conformal_score=float(np.quantile(score,min(1,np.ceil((len(score)+1)*.9)/len(score)),method='higher'));return self

    def predict(self,frame):
        # Only the LightGBM component has a separate net/quantile head. It is
        # reported as such, not falsely called an independent net ensemble.
        source=next(m for m in self.models if m.net_models);result=source.predict(frame);raw,disagreement=self.raw(frame);result['raw_p']=raw;result['p']=self.calibrator.predict(raw);result['disagreement']=disagreement;result['ood']=np.asarray([m.predict(frame).ood for m in self.models]).any(axis=0);result['positive_set']=1-result.p<=self.conformal_score;result['negative_set']=result.p<=self.conformal_score;return result

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        for i,m in enumerate(self.models):m.save(folder/f'component_{i}')
        write_json(folder/'mixture.json',dict(weights=self.weights,correlations=self.correlations,calibrator=self.calibrator.state(),conformal_score=self.conformal_score,parts=len(self.models),qualified=False,agreement_is_not_independent_evidence=True))
        hashes={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file() and p.name!='mixture_integrity.json'};write_json(folder/'mixture_integrity.json',hashes)

    @classmethod
    def load(cls,folder):
        folder=Path(folder).resolve();hashes=json.loads((folder/'mixture_integrity.json').read_text())
        for name,digest in hashes.items():
            p=(folder/name).resolve()
            if not p.is_relative_to(folder) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Mixture integrity check failed')
        state=json.loads((folder/'mixture.json').read_text());obj=cls([ProbabilityModel.load(folder/f'component_{i}') for i in range(state['parts'])]);obj.weights=state['weights'];obj.correlations=state['correlations'];obj.conformal_score=state['conformal_score'];obj.calibrator=ProbabilityCalibration();obj.calibrator.slope=state['calibrator']['slope'];obj.calibrator.intercept=state['calibrator']['intercept'];return obj
