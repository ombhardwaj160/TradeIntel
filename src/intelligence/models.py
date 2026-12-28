"""Small shared tree/rank models and fitted uncertainty controls."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from src.intelligence.labels import sample_uniqueness
from src.intelligence.validation import BinaryCalibration,conformal_radius


FROZEN_PARAMS=dict(trees=120,depth=3,learning_rate=.035,threads=2,seed=17,minimum_leaf=80)


def _weights(frame):
    weight=sample_uniqueness(frame).to_numpy()
    counts=frame.groupby('origin_time').origin_time.transform('size').to_numpy()
    weight=weight/np.maximum(counts,1)
    return weight/(weight.mean() or 1.)


def _relevance(frame):
    return np.minimum(4,np.floor(frame.groupby('origin_time').net_return_pct.rank(pct=True).to_numpy()*5)).astype(int)


def pseudo_bayesian_weights(probabilities,labels,times,iterations=300):
    """Bayesian-bootstrap model weights on earlier date-cluster log scores."""
    p=np.clip(np.asarray(probabilities),1e-6,1-1e-6);y=np.asarray(labels)
    loss=-(y[None,:]*np.log(p)+(1-y[None,:])*np.log(1-p))
    daily=pd.DataFrame(loss.T).assign(time=np.asarray(times)).groupby('time').mean().to_numpy()
    if len(daily)<20:raise ValueError('At least 20 earlier dates required for ensemble weighting')
    rng=np.random.default_rng(17);wins=np.full(p.shape[0],.5)
    for _ in range(iterations):
        w=rng.dirichlet(np.ones(len(daily)));best=int(np.argmin(w@daily));wins[best]+=1
    weights=wins/wins.sum()
    return weights,dict(method='Pseudo-BMA via Bayesian bootstrap of date-cluster log scores',dates=len(daily),iterations=iterations,weights=weights.tolist(),assumption='Models and market outcomes remain dependent; these are ensemble weights, not stock-confidence percentages')


class OOD:
    def fit(self,x):
        a=np.asarray(x,float)
        self.center=np.nanmedian(a,axis=0);self.scale=np.nanquantile(a,.75,axis=0)-np.nanquantile(a,.25,axis=0)
        self.scale=np.maximum(np.nan_to_num(self.scale,nan=1.),.001)
        self.center=np.nan_to_num(self.center)
        z=np.clip(np.nan_to_num((a-self.center)/self.scale),-10,10)
        if len(z)>25000:z=z[np.random.default_rng(17).choice(len(z),25000,replace=False)]
        cov=LedoitWolf().fit(z)
        self.precision=cov.precision_;self.location=cov.location_
        distances=np.einsum('ij,jk,ik->i',z-self.location,self.precision,z-self.location)
        self.threshold=float(np.quantile(distances,.995))
        return self

    def score(self,x):
        a=np.asarray(x,float);missing=np.mean(~np.isfinite(a),axis=1)
        z=np.clip(np.nan_to_num((a-self.center)/self.scale),-10,10)-self.location
        distance=np.einsum('ij,jk,ik->i',z,self.precision,z)
        return distance,(distance>self.threshold)|(missing>.2)

    def state(self):return dict(center=self.center.tolist(),scale=self.scale.tolist(),location=self.location.tolist(),precision=self.precision.tolist(),threshold=self.threshold)


class SharedModels:
    """Models are fitted across stocks with date-purged inputs supplied by engine."""
    def __init__(self,features,parameters=None):self.features=features;self.parameters=parameters or FROZEN_PARAMS.copy()

    def fit(self,frame):
        from lightgbm import LGBMClassifier,LGBMRegressor,LGBMRanker
        from xgboost import XGBClassifier,XGBRanker
        p=self.parameters
        common=dict(n_estimators=p['trees'],max_depth=p['depth'],learning_rate=p['learning_rate'],n_jobs=p['threads'],random_state=p['seed'])
        lgb=dict(common,num_leaves=2**p['depth']-1,min_child_samples=p['minimum_leaf'],verbosity=-1)
        x=frame[self.features].to_numpy(np.float32);y=frame.target_before_stop.to_numpy(int);w=_weights(frame)
        if len(np.unique(y))<2:raise ValueError('Target-before-stop classifier requires both outcomes')
        self.classifiers=[LGBMClassifier(**lgb),XGBClassifier(**common,tree_method='hist',objective='binary:logistic',eval_metric='logloss')]
        for model in self.classifiers:model.fit(x,y,sample_weight=w)
        self.regressor=LGBMRegressor(**lgb,objective='huber').fit(x,frame.net_return_pct,sample_weight=w)
        self.quantiles={}
        for q in (.1,.5,.9):self.quantiles[q]=LGBMRegressor(**lgb,objective='quantile',alpha=q).fit(x,frame.net_return_pct,sample_weight=w)
        self.close_regressor=LGBMRegressor(**lgb,objective='huber').fit(x,frame.fixed_return.to_numpy(),sample_weight=w)
        self.rankers=[LGBMRanker(**lgb,objective='lambdarank',label_gain=[0,1,3,7,15]),XGBRanker(**common,tree_method='hist',objective='rank:pairwise')]
        relevance=_relevance(frame);groups=frame.groupby('origin_time',sort=False).size().to_numpy()
        self.rankers[0].fit(x,relevance,group=groups,sample_weight=w)
        group_weights=pd.Series(w,index=frame.index).groupby(frame.origin_time,sort=False).mean().to_numpy()
        self.rankers[1].fit(x,relevance,group=groups,sample_weight=group_weights)
        mask=frame.primary_signal.to_numpy(bool)
        self.meta=None
        if mask.sum()>=200 and frame.loc[mask,'meta_profitable'].nunique()==2:
            self.meta=LGBMClassifier(**lgb).fit(x[mask],frame.loc[mask,'meta_profitable'].to_numpy(int),sample_weight=w[mask])
        self.ood=OOD().fit(x);self.training_frequency=float(y.mean());self.training_stocks=int(frame.instrument.nunique())
        return self

    def calibrate(self,weight,calibration,conformal):
        xp=weight[self.features].to_numpy(np.float32)
        wp=[m.predict_proba(xp)[:,1] for m in self.classifiers]
        self.weights,self.weight_report=pseudo_bayesian_weights(wp,weight.target_before_stop.to_numpy(),weight.origin_time)
        cp=self.raw(calibration)
        dates=sorted(calibration.origin_time.unique());cut=dates[len(dates)//2]
        early=(calibration.origin_time<cut).to_numpy();late=~early;y=calibration.target_before_stop.to_numpy(int)
        candidates=[]
        for method in ('temperature','isotonic'):
            try:
                model=BinaryCalibration(method).fit(cp['p_raw'][early],y[early]);score=float(np.mean((model.predict(cp['p_raw'][late])-y[late])**2));candidates.append((score,method))
            except ValueError:continue
        if not candidates:raise ValueError('Probability calibration has insufficient chronological outcomes')
        chosen=min(candidates)[1];self.calibration=BinaryCalibration(chosen).fit(cp['p_raw'],y)
        self.calibration_comparison=[dict(method=m,brier=s) for s,m in candidates]
        self.meta_calibration=None
        if self.meta is not None:
            mask=calibration.primary_signal.to_numpy(bool)
            try:self.meta_calibration=BinaryCalibration('temperature').fit(cp['p_meta_raw'][mask],calibration.loc[mask,'meta_profitable'].to_numpy(int))
            except ValueError:pass
        cq=self.raw(conformal)
        scores=np.maximum.reduce([cq['q_low']-conformal.net_return_pct.to_numpy(),conformal.net_return_pct.to_numpy()-cq['q_high'],np.zeros(len(conformal))])
        self.radius=float(np.quantile(scores,min(1,np.ceil((len(scores)+1)*.8)/len(scores)),method='higher'))
        self.calibration_dates=dict(weight_start=str(weight.origin_time.min()),weight_end=str(weight.origin_time.max()),probability_start=str(calibration.origin_time.min()),probability_end=str(calibration.origin_time.max()),conformal_start=str(conformal.origin_time.min()),conformal_end=str(conformal.origin_time.max()))
        return self

    def raw(self,frame):
        x=frame[self.features].to_numpy(np.float32)
        p=np.asarray([m.predict_proba(x)[:,1] for m in self.classifiers]);weights=getattr(self,'weights',np.ones(len(p))/len(p))
        quantiles=np.sort(np.asarray([self.quantiles[q].predict(x) for q in (.1,.5,.9)]),axis=0)
        return dict(p_raw=np.average(p,axis=0,weights=weights),disagreement=np.std(p,axis=0),expected_net=self.regressor.predict(x),
                    expected_close_return=self.close_regressor.predict(x),q_low=quantiles[0],q_median=quantiles[1],q_high=quantiles[2],
                    p_meta_raw=self.meta.predict_proba(x)[:,1] if self.meta is not None else np.full(len(x),np.nan),
                    rank_lightgbm=self.rankers[0].predict(x),rank_xgboost=self.rankers[1].predict(x))

    def predict(self,frame):
        raw=self.raw(frame)
        distance,outside=self.ood.score(frame[self.features].to_numpy(np.float32))
        raw.update(p_target=self.calibration.predict(raw['p_raw']),p_meta=self.meta_calibration.predict(raw['p_meta_raw']) if self.meta_calibration else np.full(len(frame),np.nan),
                   low=raw['q_low']-self.radius,high=raw['q_high']+self.radius,ood=outside,ood_distance=distance)
        return pd.DataFrame(raw,index=frame.index)

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);files={}
        named=[('lightgbm_target',self.classifiers[0]),('lightgbm_net',self.regressor),('lightgbm_close',self.close_regressor),('lightgbm_rank',self.rankers[0])]
        named.extend((f'lightgbm_quantile_{q}',m) for q,m in self.quantiles.items())
        if self.meta is not None:named.append(('lightgbm_meta',self.meta))
        for name,model in named:
            path=folder/(name+'.txt');model.booster_.save_model(str(path));files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for name,model in [('xgboost_target',self.classifiers[1]),('xgboost_rank',self.rankers[1])]:
            path=folder/(name+'.json');model.save_model(str(path));files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        state=dict(features=self.features,parameters=self.parameters,weights=self.weights.tolist(),calibration=self.calibration.state(),
                   meta_calibration=self.meta_calibration.state() if self.meta_calibration else None,radius=self.radius,ood=self.ood.state(),
                   training_frequency=self.training_frequency,training_stocks=self.training_stocks,files=files)
        (folder/'model_state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
        return state

    @classmethod
    def load(cls,folder):
        """Read only hash-checked native formats; never unpickle artifacts."""
        import lightgbm as lgb
        from xgboost import XGBClassifier,XGBRanker
        folder=Path(folder).resolve();state=json.loads((folder/'model_state.json').read_text(encoding='utf-8'))
        for name,digest in state['files'].items():
            path=(folder/name).resolve()
            if path.parent!=folder or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Model artifact integrity check failed')
        class Classifier:
            def __init__(self,booster):self.booster=booster
            def predict_proba(self,x):
                p=self.booster.predict(x);return np.column_stack([1-p,p])
        def booster(name):return lgb.Booster(model_file=str(folder/(name+'.txt')))
        def calibration(value):
            if value is None:return None
            obj=BinaryCalibration(value['method']);obj.temperature=value['temperature']
            if value['method']=='isotonic':
                from sklearn.isotonic import IsotonicRegression
                obj.isotonic=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(value['x'],value['y'])
            return obj
        obj=cls(state['features'],state['parameters']);xgb=XGBClassifier();xgb.load_model(folder/'xgboost_target.json')
        rank=XGBRanker();rank.load_model(folder/'xgboost_rank.json')
        obj.classifiers=[Classifier(booster('lightgbm_target')),xgb];obj.regressor=booster('lightgbm_net');obj.close_regressor=booster('lightgbm_close')
        obj.quantiles={q:booster(f'lightgbm_quantile_{q}') for q in (.1,.5,.9)};obj.rankers=[booster('lightgbm_rank'),rank]
        obj.meta=Classifier(booster('lightgbm_meta')) if 'lightgbm_meta.txt' in state['files'] else None
        obj.weights=np.asarray(state['weights']);obj.calibration=calibration(state['calibration']);obj.meta_calibration=calibration(state['meta_calibration']);obj.radius=state['radius']
        obj.training_frequency=state['training_frequency'];obj.training_stocks=state['training_stocks'];obj.ood=OOD()
        for key,value in state['ood'].items():setattr(obj.ood,key,np.asarray(value) if isinstance(value,list) else value)
        return obj
