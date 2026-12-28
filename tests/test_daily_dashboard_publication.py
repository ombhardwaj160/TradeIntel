from datetime import date
import pandas as pd
from src.intelligence.data import MarketArchive
from src.intelligence.paths import ResearchPaths
from src.intelligence.bridge import publish_dashboard_history
from src.intelligence.quality import reconcile_eod
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.instrument_registry import InstrumentRegistry
from src.data.schemas import AssetClass


def candles():
    return pd.DataFrame(dict(timestamp=pd.date_range('2026-11-25',periods=3,tz='Asia/Kolkata'),open=[100.,101.,102.],high=[102.,103.,104.],low=[99.,100.,101.],close=[101.,102.,103.],volume=[1000,1000,1000]))


def test_sector_index_is_published_as_index_without_fake_equity_reconciliation(tmp_path,monkeypatch):
    import src.intelligence.bridge as bridge
    monkeypatch.setattr(bridge,'runtime',lambda:tmp_path)
    archive=MarketArchive(ResearchPaths(tmp_path/'archive'));version=archive.commit(candles(),'NSE:NIFTYIT','1d','TEST','fixture',price_basis='provider_split_adjusted');store=ParquetCandleStore(tmp_path/'dashboard');manifests=ManifestManager(tmp_path/'manifests',tmp_path/'journal.sqlite3');registry=InstrumentRegistry(tmp_path/'journal.sqlite3')
    result=publish_dashboard_history(archive,store,manifests,registry)
    assert result['published']==1 and not result['failures']
    assert registry.get_instrument('NSE:NIFTYIT').asset_class==AssetClass.INDEX
    manifest=manifests.get_manifest('archive_'+version['id'][:32]);assert not manifest.validation_summary['latest_eod_reconciled']
    assert not list((tmp_path/'dashboard/.staging').glob('*'))


def test_equity_requires_actual_matching_close_before_publication(tmp_path,monkeypatch):
    import src.intelligence.bridge as bridge
    import src.intelligence.quality as quality
    monkeypatch.setattr(bridge,'runtime',lambda:tmp_path);monkeypatch.setattr(quality,'get_public',lambda *args:(_ for _ in ()).throw(AssertionError('Validated reference already supplied')))
    archive=MarketArchive(ResearchPaths(tmp_path/'archive'));archive.commit(candles(),'NSE:TEST','1d','TEST','fixture',price_basis='provider_split_adjusted');store=ParquetCandleStore(tmp_path/'dashboard');manifests=ManifestManager(tmp_path/'manifests',tmp_path/'journal.sqlite3');registry=InstrumentRegistry(tmp_path/'journal.sqlite3')
    assert publish_dashboard_history(archive,store,manifests,registry)['published']==0
    records=reconcile_eod(archive,date(2026,11,27),reference={'TEST':103.});assert records[0]['status']=='MATCH'
    result=publish_dashboard_history(archive,store,manifests,registry);assert result['published']==1 and not result['failures']
    assert publish_dashboard_history(archive,store,manifests,registry)['published']==0
