import sqlite3
import json
import numpy as np
import pandas as pd
import pytest
import prospective as p
from src.intelligence.daily.calendar import Calendar

DAYS = pd.bdate_range("2026-01-05",periods=36).strftime("%Y-%m-%d").tolist()
NOW = p.stamp(DAYS[30],19)
MATURE = p.stamp(DAYS[-1],19)
CAL = Calendar([], [2026])


def frames():
    result={}
    for j,d in enumerate(DAYS):
        a=np.arange(30)
        price=30+a+np.sin(j+a)*.2
        prev=30+a+np.sin(j+a-1)*.2
        if j>=31:
            price=np.round((30+a+np.sin(30+a)*.2)*20)/20
            if j>31:
                prev=price
        f=pd.DataFrame(dict(open=price,high=price+.1,low=price-.1,close=price,
                            previous_close=prev,volume=1e5+a*100+j*100),
                       index=pd.Index(["S"+str(i) for i in a],name="symbol"))
        result[d]=f
    return result


@pytest.fixture
def cohort():
    data=frames()
    f=p.features(data,DAYS[:31],NOW,NOW)
    prod=pd.DataFrame(dict(close=f.origin_close.to_numpy(),p=.43),index="NSE:"+f.symbol)
    rows=p.compare_inputs(f,prod,p.models(p.runtime()))
    assert len(rows)>1
    return data,rows


def test_paired_models(tmp_path,cohort):
    _,rows=cohort
    for r in rows:
        assert set(r["models"])==set(p.NAMES)
        for name in [*p.PINS,"prevalence"]:
            m=r["models"][name]
            assert sum(m["probabilities"])==pytest.approx(1.)
            assert 0<=m["quantity"]<=m["risk"]<=m["cash"]
    db=p.ShadowLedger(tmp_path/"test.db")
    args=(db,rows,DAYS[:31],DAYS[31:],dict(pins=p.PINS))
    assert p.publish(*args,NOW)==len(rows)
    assert p.publish(*args,NOW)==0
    with pytest.raises(ValueError):
        p.publish(*args,p.stamp(DAYS[31],9))
    with db.connect() as c:
        assert c.execute("select count(distinct created_at) from predictions").fetchone()[0]==1
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("UPDATE predictions SET body='{}'")
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("DELETE FROM predictions")
    report=p.summary(db.path)
    assert all(x["resolved"]==0 for x in report["cumulative"].values())
    json.dumps(report,allow_nan=False)


def test_resolution_and_matching(tmp_path,monkeypatch,cohort):
    data,rows=cohort
    db=p.ShadowLedger(tmp_path/"test.db")
    p.publish(db,rows,DAYS[:31],DAYS[31:],{},NOW)
    assert p.resolve(db,tmp_path,CAL,MATURE-p.timedelta(days=1))==dict(immature=len(rows))
    first=data[DAYS[31]]
    first.loc[rows[0]["symbol"],"high"]=200.
    first.loc[rows[1]["symbol"],["high","low"]]=[200.,1.]
    missing=rows[-1]["symbol"]
    removed=first.loc[missing].copy()
    first.drop(missing,inplace=True)
    monkeypatch.setattr(p,"reports",lambda *args:(data,{}))
    counts=p.resolve(db,tmp_path,CAL,MATURE)
    assert counts["target"]==counts["stop"]==counts["unresolved"]==1
    assert len(p.pending(db))==1
    first.loc[missing]=removed
    assert p.resolve(db,tmp_path,CAL,MATURE)=={"expiry":1}
    assert p.resolve(db,tmp_path,CAL,MATURE)=={}
    with db.connect() as c:
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("DELETE FROM outcomes")
    result=p.summary(db.path)
    json.dumps(result,allow_nan=False)
    assert result["mature_dates"]==1 and not result["milestone_reached"]
    for name,x in result["cumulative"].items():
        assert x["resolved"]==len(rows)
        assert x["top_10"]["issued"]==int(np.ceil(len(rows)*.1)) if name!="prevalence" else True
        if name in p.PINS:
            y=np.arange(len(rows))==0
            scores=np.array([r["models"][name]["score"] for r in rows])
            assert x["brier"]==pytest.approx(np.mean((scores-y)**2))
    assert result["cumulative"]["prevalence"]["brier_skill"]==pytest.approx(0.)


def test_missing_and_clock(tmp_path,monkeypatch):
    monkeypatch.setattr(p,"official_sources",lambda *a,**k:({},{"day":"missing"}))
    with pytest.raises(ValueError,match="Missing"):
        p.reports(tmp_path,DAYS,NOW)
    assert p.schedule(CAL,NOW)==(DAYS[:31],DAYS[31:])
    with pytest.raises(ValueError):
        p.schedule(CAL,p.stamp(DAYS[31],9))
    monkeypatch.setitem(p.PINS,"frozen","invalid")
    with pytest.raises(ValueError,match="Artifact"):
        p.models(p.runtime())


def test_sixty_date_review(tmp_path,cohort):
    data,rows=cohort
    db=p.ShadowLedger(tmp_path/"milestone.db")
    data[DAYS[31]].loc[rows[0]["symbol"],"high"]=200.
    outcomes=[p.outcome(dict(r,sessions=DAYS[31:]),data) for r in rows[:3]]
    assert outcomes[0]["one_share_scenario"]["fees"]>0
    dates=pd.bdate_range("2026-01-01",periods=65).strftime("%Y-%m-%d").tolist()
    for i,day in enumerate(dates[:60]):
        assert p.publish(db,rows[:3],[day],dates[i+1:i+6],{},p.stamp(day,19))==3
    with db.connect() as c:
        for i,record in enumerate(p.pending(db)):
            result=outcomes[i%3]
            c.execute("INSERT INTO outcomes VALUES(?,?,?,?,?)",
                      (record["id"],"test","fixture",p.encode(result),p.fingerprint(result)))
    summary=p.summary(db.path)
    assert summary["milestone_reached"] and summary["mature_dates"]==60
    assert summary["rolling_20"]["overnight"]["resolved"]==60
    assert "brier_blocks" in summary["cumulative"]["frozen"]
    assert "paired_overnight_minus_frozen" in summary
    json.dumps(summary,allow_nan=False)


def test_daily_offline_block(tmp_path,monkeypatch,capsys):
    import hashlib
    raw=b'{"CM":[{"tradingDate":"01-Jan-2026"}]}'
    sha=hashlib.sha256(raw).hexdigest()
    folder=tmp_path/"daily/calendar"
    folder.mkdir(parents=True)
    (folder/(sha+".json")).write_bytes(raw)
    calendar=Calendar([p.date(2026,1,1)],[2026])
    monkeypatch.setattr(p,"runtime",lambda:tmp_path)
    monkeypatch.setattr(p,"clock",lambda:NOW)
    monkeypatch.setattr(p,"load",lambda refresh:(calendar,dict(sha256=sha,fetched_at=NOW.isoformat())))
    monkeypatch.setattr(p.sys,"argv",["prospective.py","daily"])
    with pytest.raises(SystemExit) as err:
        p.main()
    assert err.value.code==2
    assert "Missing or invalid" in json.loads(capsys.readouterr().out)["blocked"]
    assert not (tmp_path/"daily/h5_prospective/comparison.sqlite3").exists()

