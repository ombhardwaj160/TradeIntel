"""Trace the active model through pinned origin candles and current policy gates."""
import sqlite3
from datetime import datetime

from audit import APP,HERE,R,WORK,check,pin,read,rows,write


def main():
    import psutil
    from src.intelligence.research_job_guard import ResearchJob
    process=psutil.Process(); process.cpu_affinity(process.cpu_affinity()[:2]); job=ResearchJob(4*2**30)
    import numpy as np
    import pandas as pd
    from src.intelligence.alpha_features import enrich_stock
    from src.intelligence.reliability import official_match,official_sources,canonical_candles
    check()
    artifacts=read(HERE/'AUDIT_RECEIPT.json')
    f=pd.DataFrame(rows())
    x=f[f.model.eq('xgb')]
    versions={}
    db=R/'intelligence'/'research.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        for key in x.source_version.unique():
            row=c.execute('SELECT * FROM versions WHERE id=?',(key,)).fetchone()
            assert row is not None
            versions[key]=dict(row)
    date_info=[]
    fields=['ret1','ret5','ret20','vol20','log_turnover','momentum_acceleration','rvol20']
    for day,group in x.groupby('session'):
        observed_before=0
        for r in group.itertuples(index=False):
            v=versions[r.source_version]
            assert v['instrument']==r.instrument
            # Creation comes from the immutable row; sources used to build it
            # must already have been observed.
            observed_before+=datetime.fromisoformat(v['observed_at'])<=datetime.fromisoformat(r.created)
        assert observed_before==len(group)
        assert group.origin.nunique()==1
        snapshots={}
        for (path,sha),batch in group.groupby(['path','input_sha']):
            snapshot=pd.read_parquet(pin(path,sha),columns=['instrument',*fields]).set_index('instrument')
            snapshots[sha]=snapshot
            assert snapshot.index.is_unique and batch.instrument.isin(snapshot.index).all()
        origin=group.origin.iloc[0][:10]
        official,errors=official_sources(R,[origin,day],allow_download=False)
        assert not errors
        samples=[]
        ordered=group.sort_values('instrument')
        sample=ordered.iloc[[0,len(group)//2,len(group)-1]]
        missing=ordered[~ordered.input_sha.isin(sample.input_sha)].drop_duplicates('input_sha')
        for _,picked in pd.concat([sample,missing]).iterrows():
            v=versions[picked.source_version]
            raw=pd.read_parquet(pin(v['path'],v['sha256']))
            symbol=picked.instrument.split(':',1)[1]
            proof=official_match(raw,symbol,[origin],official)
            assert proof['accepted'],(day,symbol,proof['errors'])
            origin_slice=raw[pd.to_datetime(raw.timestamp,utc=True).dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m-%d').le(origin)]
            computed=enrich_stock(origin_slice).iloc[-1]
            np.testing.assert_allclose(snapshots[picked.input_sha].loc[picked.instrument,fields].to_numpy(float),
                computed[fields].to_numpy(float),rtol=1e-6,atol=1e-6)
            assert origin==canonical_candles(origin_slice).iloc[-1].session_id
            samples.append(dict(instrument=picked.instrument,sha256=v['sha256']))
        date_info.append(dict(session=day,official_origin_sha=official[origin]['record']['sha256'],
            official_close_sha=official[day]['record']['sha256'],observed_precreation=observed_before,
            snapshots=group.input_sha.value_counts().to_dict(),raw_samples=samples))
    pointer=read(R/'phase7/latest.json')
    report=read(pin(R/'phase7'/pointer['report'],pointer['sha256']))
    config=read(R/'daily/config.json')
    previous=read(WORK/'phase14/PRESERVATION_CHECK.json')
    assert {k:config[k] for k in previous['adaptive']['config']}==previous['adaptive']['config']
    assert not config['live_orders'] and not config['automatic_promotion']
    pin(WORK/'phase11/V3_MODEL_PROTOCOL.json',previous['v3_protocol_sha256'])
    pin(WORK/'phase12/PROSPECTIVE_VALIDATION_PROTOCOL.json',previous['prospective']['plan_sha256'])
    launched=max((R/'daily'/'checkpoints').glob('daily_20261208*.json'),key=lambda p:p.stat().st_mtime)
    checkpoint=read(launched)
    pins={'artifact':artifacts['artifact_sha'],'lookback_receipts':date_info,
          'adaptive':report['research_eligibility'],'mistake_memory':report['memory'],'drift_alerts':report['drift_alerts'],
          'report_session':report['session'],'checkpoint':checkpoint['id'],'checkpoint_status':checkpoint['status'],
          'scoring_wrote_ledgers':False,'job':job.status()}
    write(HERE/'LINEAGE_AND_GATES.json',pins)
    print(f'Pinned provenance for {len(x)} XGBoost rows, {sum(len(r["raw_samples"]) for r in date_info)} '
          'raw stock histories and five official report pairs.',flush=True)


if __name__=='__main__':
    main()
