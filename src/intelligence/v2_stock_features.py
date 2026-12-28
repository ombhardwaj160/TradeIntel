"""Vectorized historical stock features with explicit causal date and identity boundaries."""
import numpy as np
import pandas as pd

from src.intelligence.phase10_stock import ACTION_BOUNDARIES, IDENTITY, percentile, ranks


def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),
                     where=np.isfinite(b)&(b!=0))


def mean_leave_one(values, admitted):
    complete=np.isfinite(values)&admitted
    clean=np.where(complete,values,0.)
    total=clean.sum(axis=1,keepdims=True)
    count=complete.sum(axis=1,keepdims=True)
    return divide(total-clean,count-complete),divide(total[:,0],count[:,0])


def rolling_beta(stock, market):
    dm=market-market.mean(axis=0)
    ds=stock-stock.mean(axis=0)
    return divide((ds*dm).sum(axis=0),(dm*dm).sum(axis=0))


class Panel:
    def __init__(self,bars,slate,bridge=None,*,symbol_keys=False):
        if sorted(set(slate))!=list(slate) or set(bars.day)-set(slate):
            raise ValueError('Mismatched historical session slate')
        if not bars.price_basis.eq('as_traded').all():
            raise ValueError('Unverified historical price basis')
        self.slate=list(slate)
        if symbol_keys:
            # Daily EQ bhavcopies lack ISINs. Keep these keys distinct from verified ISINs.
            if not (bars.exchange.eq("NSE") & bars.series.eq("EQ")
                    & bars["isin"].eq("EQ:"+bars.symbol)).all():
                raise ValueError("Expected explicit NSE EQ symbol keys")
        else:
            bars=bars[bars['isin'].str.startswith('INE')]
        shape_keys=bars.set_index(['day',*IDENTITY]).index
        if not shape_keys.is_unique:
            raise ValueError('Duplicated security-session key')
        self.keys=pd.MultiIndex.from_frame(bars[IDENTITY].drop_duplicates()).sort_values()
        def matrix(field):
            return (bars.pivot(index='day',columns=IDENTITY,values=field)
                    .reindex(index=slate,columns=self.keys).to_numpy(dtype='float64'))
        self.c,self.o,self.v,self.previous=(matrix(f) for f in ('close','open','volume','official_previous_close'))
        self.action=np.array([[day in ACTION_BOUNDARIES.get(key[1],()) for key in self.keys] for day in slate])
        ambiguous=bars.duplicated(['day','exchange','isin'],keep=False)
        self.unique=np.ones(self.c.shape,bool)
        if ambiguous.any():
            rows={day:i for i,day in enumerate(self.slate)}
            for row in bars.loc[ambiguous,['day',*IDENTITY]].itertuples(index=False,name=None):
                self.unique[rows[row[0]],self.keys.get_loc(tuple(row[1:]))]=False
        prior=np.vstack([np.full(self.c.shape[1],np.nan),self.c[:-1]])
        coherent=(np.abs(self.previous-prior)<=.00500001)&self.unique&~self.action
        if bridge is not None:
            predecessor,special,successor,notice=bridge
            i=self.slate.index(successor)
            if i==0 or self.slate[i-1]!=predecessor or not predecessor<special<successor or not notice.day.eq(special).all():
                raise ValueError('Special-session evidence is outside its exact calendar boundary')
            if not notice.price_basis.eq('as_traded').all():
                raise ValueError('Special session has unknown quote basis')
            duplicated=notice.duplicated(['exchange','isin'],keep=False)
            matched=notice.loc[~duplicated].set_index(IDENTITY,verify_integrity=True).reindex(self.keys)
            safe=~np.array([special in ACTION_BOUNDARIES.get(key[1],()) for key in self.keys])
            bridged=(np.abs(matched.official_previous_close.to_numpy(float)-self.c[i-1])<=.00500001)&(
                np.abs(self.previous[i]-matched.close.to_numpy(float))<=.00500001)&(
                matched.volume.to_numpy(float)>0)&safe&~self.action[i]&self.unique[i]
            coherent[i]=bridged
        self.valid=(self.c>0)&(self.o>0)&(self.v>0)&self.unique&~self.action
        eligible_prior=np.vstack([np.zeros(self.c.shape[1],bool),(self.c[:-1]>0)&self.unique[:-1]])
        self.boundary=coherent&self.valid&eligible_prior
        self.ret=np.where(self.boundary,divide(self.c,prior)-1,np.nan)
        self.intraday=np.where(self.boundary,divide(self.c,self.o)-1,np.nan)
        self.market_loo,self.market=mean_leave_one(self.ret,self.boundary)
        self.intra_loo,_=mean_leave_one(self.intraday,self.boundary)

    def features(self, origin):
        if not 30<=origin<len(self.slate):
            raise ValueError('At least 31 causal session bars required')
        first=origin-30
        prior_admitted=self.valid[first:origin+1].all(axis=0)&self.boundary[first+1:origin+1].all(axis=0)
        indices=np.flatnonzero(prior_admitted)
        slice20=slice(origin-19,origin+1)
        closes=self.c[origin-20:origin+1,indices]
        volume=self.v[origin-20:origin+1,indices]
        ret=self.ret[slice20,indices]
        market=self.market_loo[slice20,indices]
        beta=rolling_beta(ret,market)
        residual=ret-beta*market
        sigma=np.std(ret,axis=0,ddof=1)
        relative=divide(volume[-1],volume[:-1].mean(axis=0))
        momentum5=divide(closes[-1],closes[-6])-1
        q=divide(np.abs(ret),closes[1:]*volume[1:]/1e6).mean(axis=0)
        gap=divide(self.o[origin,indices],self.c[origin-1,indices])-1
        vol_change=np.diff(np.log(volume),axis=0)
        centred=(ret-ret.mean(axis=0),vol_change-vol_change.mean(axis=0))
        vol_price=divide((centred[0]*centred[1]).sum(axis=0),np.sqrt((centred[0]**2).sum(axis=0)*(centred[1]**2).sum(axis=0)))
        stress=market<0
        stress_count=stress.sum(axis=0)
        stress_mean=divide(np.where(stress,residual,0).sum(axis=0),np.where(stress_count>=3,stress_count,0))
        frame=pd.DataFrame(dict(ret1=ret[-1],momentum5=momentum5,momentum20=divide(closes[-1],closes[0])-1,
            relative_volume=relative,volume_confirmation=np.sign(momentum5)*np.maximum(0,np.log(relative)),
            negative_volatility20=-sigma,beta20=beta,residual1=residual[-1],residual_momentum5=residual[-5:].sum(axis=0),
            residual_volatility20=np.std(residual,axis=0,ddof=1),liq_quality=-q,
            drawdown20=divide(closes[-1],closes.max(axis=0))-1,recovery20=divide(closes[-1],closes.min(axis=0))-1,
            vol_price_corr20=vol_price,gap1=gap,vol_expansion=divide(np.std(ret[-5:],axis=0,ddof=1),sigma),
            stress_residual=stress_mean,origin_close=closes[-1],vol_adjusted_reversion=-ret[-1]/np.maximum(sigma,.002)),
            index=self.keys[indices])
        required=['ret1','beta20','residual1','relative_volume','liq_quality','negative_volatility20']
        admitted=np.isfinite(frame[required]).all(axis=1)
        return frame.loc[admitted],indices[admitted],int(np.isfinite(self.c[origin]).sum())

    def label(self, origin, columns, beta):
        final=origin+1
        primary=self.intraday[final,columns]
        residual=primary-beta.to_numpy()*self.intra_loo[final,columns]
        if origin+5<len(self.slate):
            intact=self.boundary[origin+1:origin+6,columns].all(axis=0)
            weekly=np.where(intact,divide(self.c[origin+5,columns],self.c[origin,columns])-1,np.nan)
        else:
            weekly=np.full(len(columns),np.nan)
        return primary,residual,weekly

    def regime(self, origin):
        recent=self.market[origin-19:origin+1]
        early=self.market[origin-24:origin-4]
        if not np.isfinite(np.r_[recent,early]).all():
            return 'unknown','unknown'
        r20=np.prod(1+recent)-1
        vol=np.std(recent,ddof=1)
        recovery=np.prod(1+early)<=.97 and np.prod(1+recent[-5:])>=1.02
        trend='recovery' if recovery else 'bull' if r20>=.03 else 'bear' if r20<=-.03 else 'sideways'
        return trend,'low' if vol<.006 else 'high' if vol>=.01 else 'middle'


def signal_scores(frame,session,market5):
    original=ranks(frame,session)
    result=original.assign(vol_adjusted_reversion=percentile(frame.vol_adjusted_reversion),
        residual_reversion=percentile(-frame.residual1),market_relative_strength=percentile(frame.momentum5-market5),
        liquidity_quality=percentile(frame.liq_quality))
    result['low_vol_reversion']=(result.low_volatility+result.mean_reversion)/2
    result['low_vol_liquidity']=(result.low_volatility+result.liquidity_quality)/2
    return result
