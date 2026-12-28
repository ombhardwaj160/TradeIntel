"""Separately fitted direction challengers; no incumbent model is mutated."""
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge

BASE = ['ret1','ret5','ret20','trend20','trend60','vol20','rvol20','body','upper_wick','lower_wick','log_turnover']
FAMILIES = {
 'market_breadth':['market_ret1','market_ret5','market_ret20','market_vol20','breadth_above20','breadth_advancers'],
 'sector_rotation':['sector_ret1','sector_ret5','sector_ret20'],
 'relative_strength':['market_relative5','market_relative20','sector_relative5','sector_relative20','rank_momentum'],
 'momentum_acceleration':['momentum_acceleration','cs_acceleration'],
 'volatility':['vol_ratio','ewma_vol','downside_vol20','range_vol','compression5_20','vol_expansion','rank_volatility'],
 'volume_price':['volume_price_divergence','volume_shock','cs_volume_shock'],
 'gaps':['gap_today','cs_gap'],
 'liquidity':['illiquidity','liquidity_change','rank_liquidity','cs_liquidity_change'],
 'global':['us_ret1','us_ret5','vix_change','us_stock_corr60','lead_lag_us1'],
}
ALL = list(dict.fromkeys(BASE + [n for group in FAMILIES.values() for n in group]))
COMMON = FAMILIES['market_breadth'] + FAMILIES['global']


def require_available_budget(runtime,requested):
    path=Path(runtime)/'phase6/FIT_BUDGET.json'
    if path.exists():
        record=json.loads(path.read_text())
        if requested>record['cap']-record['completed_fits']:raise ValueError('Registered Phase6 fit budget exhausted; a separately reviewed new research protocol is required')


class FitBudget:
    def __init__(self,maximum=140,seconds=1800):self.maximum=maximum;self.started=time.monotonic();self.seconds=seconds;self.fits=0
    def fit(self,model,*args,**kwargs):
        if self.fits>=self.maximum or time.monotonic()-self.started>self.seconds:raise TimeoutError('Pre-registered training budget exhausted')
        self.fits+=1
        return model.fit(*args,**kwargs)


class Processor:
    def fit(self,frame,names):
        self.names=[n for n in names if n in frame and frame[n].notna().mean()>=.2 and frame[n].nunique()>1]
        if not self.names:raise ValueError('No informative origin-only features')
        a=frame[self.names].to_numpy(float);self.median=np.nanmedian(a,axis=0)
        self.scale=np.maximum(np.nan_to_num(np.nanquantile(a,.75,axis=0)-np.nanquantile(a,.25,axis=0),nan=1.),.001)
        self.low=np.nanquantile(a,.01,axis=0);self.high=np.nanquantile(a,.99,axis=0)
        return self
    def transform(self,frame):
        a=frame[self.names].to_numpy(float);missing=~np.isfinite(a)
        return np.column_stack([np.clip((np.where(missing,self.median,a)-self.median)/self.scale,-12,12),missing.astype(float)]).astype('float32')
    def drift(self,frame):
        a=frame[self.names].to_numpy(float);missing=~np.isfinite(a)
        return np.mean(missing | (a<self.low) | (a>self.high),axis=1)


def date_weights(frame):
    w=1/frame.groupby('origin_time',observed=True).origin_time.transform('size').to_numpy()
    return w/w.mean()


def estimator(kind):
    if kind in ('logistic','balanced_logistic','regime_logistic'):
        return LogisticRegression(C=.1,max_iter=250,class_weight='balanced' if kind=='balanced_logistic' else None,random_state=20261201)
    if kind=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100,max_depth=3,num_leaves=7,min_child_samples=80,learning_rate=.04,reg_lambda=8,n_jobs=2,random_state=20261201,verbosity=-1,deterministic=True,force_col_wise=True)
    if kind=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100,max_depth=3,min_child_weight=30,learning_rate=.04,reg_lambda=8,subsample=.8,colsample_bytree=.8,tree_method='hist',max_bin=64,n_jobs=2,random_state=20261201)
    if kind=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=100,depth=4,learning_rate=.04,l2_leaf_reg=8,thread_count=2,random_seed=20261201,verbose=False,allow_writing_files=False)
    raise ValueError('Unregistered estimator')


class Calibrator:
    def fit(self,p,y,budget,weights=None):
        p=np.clip(p,1e-6,1-1e-6);self.prior=float(np.mean(y))
        if len(np.unique(y))<2:raise ValueError('Natural-frequency calibration requires both classes')
        self.model=budget.fit(LogisticRegression(C=.1,max_iter=200),logit(p).reshape(-1,1),y,sample_weight=weights)
        self.monotone=bool(self.model.coef_[0,0]>=0)
        return self
    def predict(self,p):
        if not self.monotone:return np.full(len(p),self.prior)
        return self.model.predict_proba(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1))[:,1]


class DirectionModel:
    def __init__(self,kind='logistic',features=None):self.kind=kind;self.features=features or ALL
    def fit(self,frame,y,budget):
        if len(np.unique(y))!=2:raise ValueError('Binary direction requires both classes')
        self.processor=Processor().fit(frame,self.features);x=self.processor.transform(frame);w=date_weights(frame)
        self.model=budget.fit(estimator(self.kind),x,y,sample_weight=w);self.classes=self.model.classes_.tolist()
        self.training_frequency=float(np.mean(y));self.branches={}
        self.regime_boundary=float(frame.market_vol20.median()) if 'market_vol20' in frame else None
        if self.kind=='regime_logistic':
            for branch,mask in [('low',frame.market_vol20<=self.regime_boundary),('high',frame.market_vol20>self.regime_boundary)]:
                if mask.sum()>=1000 and len(np.unique(np.asarray(y)[mask]))==2:
                    self.branches[branch]=budget.fit(estimator('logistic'),x[mask],np.asarray(y)[mask],sample_weight=w[mask])
        self.calibrator=None
        return self
    def raw(self,frame):
        x=self.processor.transform(frame);j=self.classes.index(1);p=self.model.predict_proba(x)[:,j]
        for branch,m in self.branches.items():
            mask=(frame.market_vol20<=self.regime_boundary).to_numpy() if branch=='low' else (frame.market_vol20>self.regime_boundary).to_numpy()
            p[mask]=m.predict_proba(x[mask])[:,list(m.classes_).index(1)]
        return p
    def calibrate(self,frame,y,budget):
        self.calibrator=Calibrator().fit(self.raw(frame),y,budget,date_weights(frame));return self
    def predict(self,frame):
        p=self.raw(frame);return self.calibrator.predict(p) if self.calibrator else p


class HierarchicalDirection:
    """Market + sector residual + stock residual, with training-only stock betas."""
    kind='hierarchical_market_sector_residual'
    def fit(self,frame,y,budget):
        self.processor=Processor().fit(frame,ALL);x=self.processor.transform(frame);w=date_weights(frame)
        common=[i for i,n in enumerate(self.processor.names) if n in COMMON]
        sector=[i for i,n in enumerate(self.processor.names) if n in FAMILIES['sector_rotation']+COMMON]
        self.common=common;self.sector=sector;self.stock=[i for i,n in enumerate(self.processor.names) if n not in COMMON]
        if not common or not sector:raise ValueError('Hierarchical market/sector context unavailable')
        first=~frame.origin_time.duplicated();market_actual=frame.market_actual.to_numpy();actual=frame.actual.to_numpy()
        self.market=budget.fit(Ridge(alpha=100),x[first][:,common],market_actual[first])
        self.market_classifier=budget.fit(LogisticRegression(C=.1,max_iter=200),x[first][:,common],market_actual[first]>0)
        self.market_volatility=budget.fit(Ridge(alpha=100),x[first][:,common],np.abs(market_actual[first]))
        self.betas={}
        for symbol,g in frame.assign(_actual=actual).groupby('instrument',observed=True):
            v=float(g.market_actual.var());beta=float(g._actual.cov(g.market_actual)/v) if v>1e-9 else 1.
            self.betas[str(symbol)]=(len(g)*np.clip(beta,-1,3)+100.)/(len(g)+100.)
        beta=np.array([self.betas.get(str(s),1.) for s in frame.instrument]);residual=actual-beta*market_actual
        temp=pd.DataFrame({'t':frame.origin_time.to_numpy(),'sector':frame.sector.astype(str).to_numpy(),'r':residual})
        group=temp.groupby(['t','sector'],observed=True);sector_r=group.r.transform('mean').to_numpy();count=group.r.transform('size').to_numpy();known=(count>=3)&frame.sector.ne('Unclassified').to_numpy()
        sector_r=np.where(known,sector_r,0.)
        self.sector_model=budget.fit(Ridge(alpha=100),x[known][:,sector],sector_r[known],sample_weight=w[known])
        self.stock_model=budget.fit(Ridge(alpha=100),x[:,self.stock],residual-sector_r,sample_weight=w)
        self.sigma=max(float(np.std(actual-self.mean(frame))),.2);self.training_frequency=float(np.mean(y));self.calibrator=None
        return self
    def mean(self,frame):
        x=self.processor.transform(frame);beta=np.array([self.betas.get(str(s),1.) for s in frame.instrument])
        sector=self.sector_model.predict(x[:,self.sector]);sector=np.where(frame.sector.ne('Unclassified'),sector,0.)
        return beta*self.market.predict(x[:,self.common])+sector+self.stock_model.predict(x[:,self.stock])
    def raw(self,frame):return expit(self.mean(frame)/self.sigma*1.6)
    def calibrate(self,frame,y,budget):self.calibrator=Calibrator().fit(self.raw(frame),y,budget,date_weights(frame));return self
    def predict(self,frame):return self.calibrator.predict(self.raw(frame))


class EqualEnsemble:
    kind='equal_weight_calibrated_ensemble'
    def __init__(self,parts):self.parts=parts
    def predict(self,frame):return np.mean([m.predict(frame) for m in self.parts],axis=0)


def balanced_sample(frame,maximum):
    if len(frame)<=maximum:return frame.copy()
    per=max(1,maximum//frame.origin_time.nunique())
    return frame.sort_values(['origin_time','instrument']).groupby('origin_time',observed=True,sort=False).head(per).head(maximum).copy()
