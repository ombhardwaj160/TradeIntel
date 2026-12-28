from pathlib import Path
import numpy as np
import pandas as pd
from src.intelligence.selective.features import FEATURES,attach_interactions
from src.quant.control import runtime


def root():return runtime()/'phase4'


def read_panel(horizon,cutoff='2023-02-28T00:00:00+05:30',latest=False):
    import duckdb
    folder=root();base=runtime()/'phase3/research_data/alpha_panel.parquet';labels=folder/'research_data'/f'labels_{int(horizon)}d.parquet';extra=folder/'research_data/extra_features.parquet'
    tmp_dir=folder.parent/'tmp';tmp_dir.mkdir(parents=True,exist_ok=True)
    c=duckdb.connect(':memory:');c.execute('SET threads=2');c.execute("SET memory_limit='2GB'");c.execute(f"SET temp_directory='{tmp_dir.as_posix()}'");c.execute('SET enable_progress_bar=false')
    try:
        columns=[r[0] for r in c.execute('DESCRIBE SELECT * FROM read_parquet(?)',[str(base)]).fetchall()];features=[n for n in FEATURES if n in columns]
        context=folder/'research_data/market_context.parquet';replaced=['market_ret1','market_ret5','market_ret20','market_vol20','hmm_risk_off','hmm_risk_on','hmm_high_vol','market_relative5','market_relative20'] if context.exists() else []
        fields=['b.instrument','b.origin_time','b.name','b.sector','b.close','b.timestamp','b.source_version']+['b."'+n+'"' for n in features if n not in replaced]
        fields+=['l.* EXCLUDE(instrument,origin_time,source_version)','x.* EXCLUDE(instrument,origin_time)']
        vix=folder/'research_data/india_vix.parquet';join=''
        if context.exists():
            fields+=['m.'+n for n in replaced if n not in ('market_relative5','market_relative20')];fields+=['b.ret5-m.market_ret5 AS market_relative5','b.ret20-m.market_ret20 AS market_relative20'];join+=' LEFT JOIN read_parquet(\''+context.as_posix()+'\') m ON b.origin_time=m.origin_time'
        if vix.exists():fields+=['v.india_vix','v.india_vix_change'];join+=' LEFT JOIN read_parquet(\''+vix.as_posix()+'\') v ON b.origin_time=v.origin_time'
        else:fields+=['NULL::FLOAT AS india_vix','NULL::FLOAT AS india_vix_change']
        query='SELECT '+','.join(fields)+' FROM read_parquet(?) b JOIN read_parquet(?) l ON b.instrument=l.instrument AND b.origin_time=l.origin_time AND b.source_version=l.source_version JOIN read_parquet(?) x ON b.instrument=x.instrument AND b.origin_time=x.origin_time'+join+' WHERE b.input_available AND b.cross_section_size>=50 AND l.past_sessions_complete AND l.known_quantity>=1'
        params=[str(base),str(labels),str(extra)]
        if latest:query+=' AND b.origin_time=(SELECT max(origin_time) FROM read_parquet(?))';params.append(str(base))
        elif cutoff is not None:
            # Same decision dates for every horizon, leaving 62 observed market
            # sessions before the old-final boundary for the 60-session labels.
            from src.intelligence.data import MarketArchive
            from src.intelligence.labels import close_times
            m,_=MarketArchive().load('NSE:NIFTY50')
            if (folder/'research_data/reference_nifty50.parquet').exists():m=pd.read_parquet(folder/'research_data/reference_nifty50.parquet')
            times=pd.DatetimeIndex(close_times(m,'1d')).tz_convert('UTC');safe=times[times<pd.Timestamp(cutoff)][-63]
            query+=' AND b.origin_time<=? AND l.decision_time<? AND (l.label_end<? OR l.label_end IS NULL)';params.extend([safe.to_pydatetime(),pd.Timestamp(cutoff).to_pydatetime(),pd.Timestamp(cutoff).to_pydatetime()])
        p=c.execute(query,params).fetchdf()
    finally:c.close()
    for name in ('origin_time','decision_time','entry_due','label_end','planned_exit','event_end','timestamp'):p[name]=pd.to_datetime(p[name],utc=True)
    p=attach_interactions(p);by=p.groupby(['origin_time','sector'],observed=True);count=by.label_open_return.transform('count');peer=(by.label_open_return.transform('sum')-p.label_open_return)/(count-1).replace(0,np.nan);p['label_sector_return']=peer.where((count>=5)&p.sector.ne('Unclassified'))
    for name in ('instrument','name','sector','source_version','outcome','product'):p[name]=p[name].astype('category')
    for name in FEATURES:
        if name not in p:p[name]=np.nan
        p[name]=p[name].astype('float32')
    return p.sort_values(['origin_time','instrument']).reset_index(drop=True)


def marks(first,last):
    import duckdb
    c=duckdb.connect(':memory:')
    try:m=c.execute('SELECT instrument,origin_time,close FROM read_parquet(?) WHERE origin_time>=? AND origin_time<=?',[str(runtime()/'phase3/research_data/alpha_panel.parquet'),pd.Timestamp(first).to_pydatetime(),pd.Timestamp(last).to_pydatetime()]).fetchdf()
    finally:c.close()
    m['origin_time']=pd.to_datetime(m.origin_time,utc=True);return m
