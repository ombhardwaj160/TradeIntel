import numpy as np
import pandas as pd
import pytest
from src.intelligence.selective.validation import folds,selective_evidence,probability_metrics
from src.intelligence.selective.models import ProbabilityModel,FAMILIES


def test_partitions_group_dates_and_purge_sixty_session_labels():
    times=pd.date_range('2010-01-01 16:00',periods=2200,freq='B',tz='Asia/Kolkata').tz_convert('UTC');ends=pd.Series(times).shift(-60)+pd.Timedelta(hours=16)
    p=pd.DataFrame(dict(origin_time=times,label_end=ends))
    for f in folds(p):
        all_stages=[f.fit,f.weight,f.calibration,f.conformal,f.threshold,f.test]
        for earlier,later in zip(all_stages[:-1],all_stages[1:]):
            assert not set(earlier)&set(later)
            assert p.iloc[earlier].label_end.max()<p.iloc[later].origin_time.min()
        assert len(f.threshold)>=290 and len(f.test)==100


def test_majority_class_ninety_five_percent_is_not_selective_evidence():
    p=pd.DataFrame(dict(origin_time=np.repeat(pd.date_range('2020-01-01',periods=300,freq='B',tz='UTC'),20)));y=np.tile([0]+[1]*19,300);r=selective_evidence(p,np.full(len(p),.99),y,.9,60)
    assert r['accuracy']==.95 and not r['qualifies_accuracy_claim']
    assert abs(r['accuracy_gain'].get('mean',1))<1e-10


def test_tiny_samples_and_missing_selected_outcomes_cannot_claim_accuracy():
    p=pd.DataFrame(dict(origin_time=pd.date_range('2020-01-01',periods=300,freq='B',tz='UTC')));prob=np.zeros(300);prob[:2]=.99;y=np.ones(300)
    r=selective_evidence(p,prob,y,.9,1);assert r['accuracy']==1 and not r['meaningful_sample']
    prob[:]=.99;y[0]=np.nan;r=selective_evidence(p,prob,y,.9,1);assert r['missing_selected']==1 and not r['meaningful_sample']
    assert probability_metrics(prob,y,p,np.full(len(p),.5))['missing']==1


@pytest.mark.parametrize('family',FAMILIES)
def test_native_classifier_roundtrip_and_named_feature_order(family,tmp_path):
    rng=np.random.default_rng(4);n=900;f=pd.DataFrame(dict(origin_time=np.repeat(pd.date_range('2018-01-01',periods=90,tz='UTC'),10),ret1=rng.normal(size=n),ret5=rng.normal(size=n),vol20=np.full(n,2.)))
    y=(f.ret1+f.ret5*.2>0).astype(float);m=ProbabilityModel(family,dict(n_estimators=3,max_depth=3,num_leaves=7,min_child_samples=30,n_jobs=2),['ret1','ret5','vol20']).fit(f,y);before=m.predict(f.iloc[:25]).p;m.save(tmp_path/family);loaded=ProbabilityModel.load(tmp_path/family);after=loaded.predict(f.iloc[:25][list(reversed(f.columns))]).p;np.testing.assert_allclose(before,after,atol=1e-10)
    if family=='statistical':
        with pytest.raises(ValueError,match='future'):ProbabilityModel(names=['label_profit']).fit(f,y)
        with pytest.raises(ValueError,match='Binary'):ProbabilityModel().fit(f,np.full(n,.5))
