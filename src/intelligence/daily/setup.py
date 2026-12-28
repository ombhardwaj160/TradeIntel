"""Capture the current model identities once; never refit them in a daily run."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,sqlite3
import pandas as pd
from src.quant.control import runtime
from src.intelligence.daily.state import home,atomic_json


def training_universe():
    import duckdb
    source=runtime()/'phase3/research_data/alpha_panel.parquet';c=duckdb.connect(':memory:');c.execute('SET threads=2')
    try:rows=c.execute('SELECT instrument,arg_max(name,origin_time) AS name,arg_max(sector,origin_time) AS sector FROM read_parquet(?) GROUP BY instrument ORDER BY instrument',[str(source)]).fetchdf().to_dict('records')
    finally:c.close()
    return rows,dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),meaning='The exact sector/name definitions used in the frozen feature panel, including high-price stocks that contribute sector context but have no feasible trade size')


def configure():
    path=home()/'frozen_evaluation.json'
    if path.exists():
        record=json.loads(path.read_text())
        if 'universe_source' not in record:
            record['universe'],record['universe_source']=training_universe();record['configuration_version']=2
            previous=path.with_name('frozen_evaluation_v1.json')
            if not previous.exists():shutil.copy2(path,previous)
            atomic_json(path,record)
        return record
    base=runtime()/'phase4';models={};metadata={}
    for h in (1,3,5,10,20,60):
        report=json.loads((base/f'snapshots/latest_{h}d.json').read_text());folder=Path(report['folder'])/'mixture'
        from src.intelligence.selective.models import AdaptiveMixture
        AdaptiveMixture.load(folder)
        models[str(h)]=dict(report=report,native_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()})
        rows=pd.read_parquet(base/'snapshots'/(report['id']+'.parquet'),columns=['instrument','name','sector'])
        for r in rows.to_dict('records'):metadata[r['instrument']]=r
    old=json.loads((runtime()/'phase3/reports/ALPHA_PANEL.json').read_text())
    from src.intelligence.data import MarketArchive
    inventory=MarketArchive().inventory()
    for ident in old['versions']:
        if ident not in metadata:
            meta=inventory.get(ident,{}).get('metadata',{});metadata[ident]=dict(instrument=ident,name=meta.get('name',ident),sector=meta.get('sector') or 'Unclassified')
    universe,source=training_universe()
    record=dict(created_at=datetime.now(timezone.utc).isoformat(),models=models,universe=universe,universe_source=source,configuration_version=2,automatic_promotion=False,live_orders=False)
    atomic_json(path,record)
    backup=home()/'backups';backup.mkdir(exist_ok=True)
    for source in (runtime()/'intelligence/research.sqlite3',base/'selective_forward.sqlite3'):
        with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as a,sqlite3.connect(backup/source.name) as b:a.backup(b)
    config=dict(version=1,timezone='Asia/Kolkata',close_run='18:30',retry_run='21:30',maximum_seconds=2400,max_download_symbols=1600,network_batch=12,threads=2,minimum_cross_section=50,minimum_challenger_sessions=120,minimum_challenger_rows=3000,minimum_new_sessions_between_trials=20,maximum_unhelpful_trials=3,automatic_promotion=False,live_orders=False,budget_inr=0)
    atomic_json(home()/'config.json',config);return record


def verify_frozen(manifest):
    for model in manifest['models'].values():
        for name,digest in model['native_files'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen evaluation model changed: '+name)
