"""Bounded market-data repair; no model fit, forecast rewrite or order calls."""
from pathlib import Path
from datetime import datetime,date
from io import BytesIO
import sys,time,json,hashlib,sqlite3
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
import pandas as pd
from src.intelligence.daily.state import home,ResearchLock,atomic_json,event
from src.intelligence.daily.setup import configure,verify_frozen
from src.intelligence.data import MarketArchive
from src.intelligence.daily.data import refresh_prices
from src.intelligence.quality import reconcile_eod
from src.intelligence.providers import NSE_INDEX_TICKERS
from src.intelligence.bridge import publish_dashboard_history
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.instrument_registry import InstrumentRegistry
from config.settings import DATABASE_PATH,MANIFESTS_DIR
from src.quant.control import runtime


def fingerprint():
    with sqlite3.connect((runtime()/'phase4/selective_forward.sqlite3').as_uri()+'?mode=ro',uri=True) as c:rows=c.execute('SELECT * FROM forecasts ORDER BY id').fetchall()
    return dict(rows=len(rows),sha256=hashlib.sha256(json.dumps(rows,default=str).encode()).hexdigest())


with ResearchLock():
    if date.today()!=date(2026,11,30):raise ValueError('This one-off repair is restricted to 30 November 2026; use the daily workflow for later sessions')
    before=fingerprint();m=configure();verify_frozen(m);archive=MarketArchive();indices=[k for k in NSE_INDEX_TICKERS if k.startswith('NSE:NIFTY') and k not in ('NSE:NIFTY50','NSE:NIFTYNEXT50')];indices=[k for k in indices if k!='NSE:BANKNIFTY'];real_inventory=archive.inventory()
    class RestrictedArchive:
        def inventory(self):return {k:v for k,v in real_inventory.items() if k in indices or k in ('NSE:NIFTY50','NSE:BANKNIFTY','NSE:INDIAVIX')}
        def load(self,*args,**kwargs):return archive.load(*args,**kwargs)
        def commit(self,*args,**kwargs):return archive.commit(*args,**kwargs)
    config=dict(max_download_symbols=12,network_batch=8);deadline=time.monotonic()+1200;result=refresh_prices(RestrictedArchive(),{'universe':[{'instrument':i} for i in indices]},date(2026,11,30),config,deadline)
    latest=json.loads((home()/'latest_report.json').read_text());daily=json.loads(Path(latest['json_path']).read_text());official=daily['steps']['official_data'];raw=Path(official['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==official['sha256'];d=pd.read_csv(BytesIO(raw)).rename(columns=lambda c:c.strip());assert pd.to_datetime(d.DATE1.astype(str).str.strip(),format='%d-%b-%Y').dt.date.eq(date(2026,11,30)).all();d=d[d.SERIES.str.strip()=='EQ'];reference=dict(zip(d.SYMBOL.str.strip(),d.CLOSE_PRICE.astype(float)));checks=reconcile_eod(archive,date(2026,11,30),reference=reference)
    store=ParquetCandleStore(runtime()/'intelligence/dashboard_data');publication=publish_dashboard_history(archive,store,ManifestManager(MANIFESTS_DIR,DATABASE_PATH),InstrumentRegistry(DATABASE_PATH),deadline=deadline);dates={}
    for ident in indices+['NSE:RELIANCE']:
        path=store._get_file_path('NSE','1d',ident)
        if path.exists():dates[ident]=str(pd.to_datetime(pd.read_parquet(path).timestamp,utc=True).max())
    after=fingerprint();assert before==after;verify_frozen(m)
    report=dict(repaired_at=datetime.now().astimezone().isoformat(),session='2026-11-30',index_refresh=result,dashboard_publication=publication,dashboard_last_candles=dates,predictions_before=before,predictions_after=after,frozen_models_unchanged=True,predictions_rewritten=False,predictions_added=0)
    destination=home()/'repairs/sector_indices_20261130';destination.mkdir(parents=True,exist_ok=True);atomic_json(destination/'verification.json',report);event('sector_index_repair_20261130','market_data_repair',report)
    (destination/'VERIFICATION.md').write_text('# 30 November evening data repair\n\n'+json.dumps(report,indent=2)+'\n\nThis supplements the original 18:30 report; it does not rewrite that report or any prediction. The regular 21:30 run uses the corrected adapter and dashboard publication.\n',encoding='utf-8')
    print(json.dumps(report),flush=True)
