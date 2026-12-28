import numpy as np
import pandas as pd
from src.intelligence.direction_models import DirectionModel,FitBudget,Processor,HierarchicalDirection
from src.intelligence.direction_metrics import probability_report,selective_thresholds
from src.intelligence.direction_research import partitions,target_frame


def frame(n=1000):
    rng=np.random.default_rng(7);x=pd.DataFrame({'origin_time':pd.date_range('2015-01-01',periods=n,tz='UTC'),'instrument':'NSE:TEST','sector':'Test','ret1':rng.normal(size=n),'market_ret1':rng.normal(size=n),'market_ret5':rng.normal(size=n),'market_ret20':rng.normal(size=n),'market_vol20':rng.uniform(1,2,size=n),'sector_ret5':rng.normal(size=n),'sector_ret20':rng.normal(size=n)})
    x['actual']=x.ret1*.2+rng.normal(size=n);x['market_actual']=x.market_ret1*.1+rng.normal(size=n);x['y']=(x.actual>0).astype(int);return x


def test_train_only_transform_does_not_fit_future_values():
    a=frame();p=Processor().fit(a,['ret1']);median=p.median.copy();b=a.copy();b.ret1=999999
    p.transform(b);assert np.array_equal(median,p.median) and (p.drift(b)>0).all()


def test_future_targets_cannot_change_predictions_or_ordering():
    a=frame();m=DirectionModel('logistic',['ret1']).fit(a.iloc[:600],a.y.iloc[:600],FitBudget()).calibrate(a.iloc[600:800],a.y.iloc[600:800],FitBudget())
    b=a.iloc[800:].copy();p=m.predict(b);b.actual=999;b.y=1-b.y
    np.testing.assert_allclose(p,m.predict(b))
    shuffled=b.sample(frac=1,random_state=9);actual=pd.Series(m.predict(shuffled),index=shuffled.index).sort_index()
    np.testing.assert_allclose(p,actual.to_numpy())


def test_abstention_does_not_hide_raw_errors():
    f=frame(100);y=np.zeros(100,int);p=np.ones(100)*.8;r=probability_report(f,y,p,selected=np.zeros(100,bool))
    assert r['accuracy']==0 and r['selected_coverage']==0 and r['raw_errors_among_abstained']==100


def test_tiny_perfect_sample_cannot_qualify_90percent():
    f=frame(30);rules=selective_thresholds(f,np.ones(30,int),np.ones(30)*.99)
    assert all(v is None for v in rules.values())


def test_majority_prediction_cannot_qualify_as_accuracy_improvement():
    f=frame(1000);f['origin_time']=np.repeat(pd.date_range('2018-01-01',periods=100,tz='UTC'),10)
    y=np.tile([1]*8+[0]*2,100);rules=selective_thresholds(f,y,np.ones(1000)*.99)
    assert all(v is None for v in rules.values())


def test_horizon_purge_and_embargo_chronological():
    f=frame(5000);f['label_end']=f.origin_time+pd.Timedelta(days=20)
    train,cal,conf,test=partitions(f,'2017-12-31',2018,2019)
    assert train.label_end.max()<cal.origin_time.min() and cal.label_end.max()<conf.origin_time.min() and conf.label_end.max()<test.origin_time.min()


def test_targets_remain_separate_and_sign_is_not_reversed():
    f=frame(3);f['close_1']=[2.,-3.,0.];f['open_1']=[-1.,4.,0.];f['market_actual']=[1.,1.,0.];f['market_relative_1']=f.close_1-f.market_actual;f['sector_relative_1']=f.close_1-.5
    f['known_cost_floor']=.3;f['end_1']=f.origin_time+pd.Timedelta(days=1);f['net_1']=0.;f['charges_1']=1.;f['quantity_1']=1;f['entry_1']=100.
    assert target_frame(f,'close_1').y.tolist()==[1,0,0]
    assert target_frame(f,'open_1').y.tolist()==[0,1,0]
    assert target_frame(f,'friction_1').y.tolist()==[1,-1,0]


def test_fit_budget_stops_uncontrolled_experiments():
    from sklearn.linear_model import LogisticRegression
    b=FitBudget(maximum=0)
    import pytest
    with pytest.raises(TimeoutError):b.fit(LogisticRegression(),[[1],[2]],[0,1])
