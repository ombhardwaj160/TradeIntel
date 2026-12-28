"""Publish sourced archive snapshots to the existing dashboard candle contract."""
from pathlib import Path
import shutil,time,uuid
import pandas as pd
from src.data.storage import ParquetCandleStore
from src.data.manifest import DatasetManifest,compute_file_sha256
from src.data.schemas import InstrumentMetadata
from src.intelligence.quality import reconciliation_status
from src.quant.control import runtime


def publish_dashboard_history(archive,store,manifests,registry,deadline=None):
    root=Path(store.root_dir).resolve()
    if not root.is_relative_to(runtime().resolve()):raise ValueError('Published dashboard datasets must stay in the D: runtime')
    checked=reconciliation_status(archive);result=dict(published=0,skipped=[],failures=[])
    for ident,version in archive.inventory().items():
        if deadline is not None and time.monotonic()>deadline:result['deferred']=True;break
        if not ident.startswith('NSE:'):continue
        from src.intelligence.providers import NSE_INDEX_TICKERS
        index=ident in NSE_INDEX_TICKERS
        check=checked.get(ident,{})
        if not index and (check.get('status')!='MATCH' or check.get('source_version')!=version['id']):result['skipped'].append(ident);continue
        stage=None
        try:
            frame,_=archive.load(ident);symbol=ident.split(':')[1];target=store._get_file_path('NSE','1d',ident)
            dataset_id='archive_'+version['id'][:32]
            old=manifests.get_manifest(dataset_id) if hasattr(manifests,'get_manifest') else None
            if old and Path(old.file_path).resolve()==target.resolve() and target.exists() and compute_file_sha256(target)==old.checksum_sha256:continue
            # Full snapshot replacement avoids mixing raw and split-adjusted bars.
            stage=root/'.staging'/uuid.uuid4().hex
            temporary=ParquetCandleStore(stage);written=temporary.write_candles_atomic(frame,ident,'NSE','1d');Path(written['file_path']).replace(target)
            manifests.save_manifest(DatasetManifest(dataset_id=dataset_id,instrument_id=ident,exchange='NSE',symbol=symbol,timeframe='1d',
                start_timestamp_utc=str(frame.timestamp.min()),end_timestamp_utc=str(frame.timestamp.max()),record_count=len(frame),source_provider='YFINANCE_ARCHIVE',source_filename=version['source'],file_path=str(target),checksum_sha256=compute_file_sha256(target),is_synthetic=False,
                validation_summary=dict(historical_provenance_verified=True,archive_version=version['id'],price_basis=version['price_basis'],latest_eod_reconciled=not index,adjustments_independently_verified=False),
                known_limitations=['Provider split-adjusted history; complete historical corporate-action reconciliation and point-in-time membership are unavailable. Source snapshot retained immutably in research archive.','Free public prices are not a verified live feed.']))
            if registry.get_instrument(ident) is None:
                from src.data.schemas import AssetClass
                registry.register_instrument(InstrumentMetadata(symbol=symbol,name=version['metadata'].get('name',symbol),exchange='NSE',asset_class=AssetClass.INDEX if index else AssetClass.EQUITY))
            result['published']+=1
        except Exception as exc:result['failures'].append(dict(instrument=ident,error=f'{type(exc).__name__}: {exc}'))
        finally:
            if stage is not None and stage.resolve().parent==(root/'.staging').resolve():
                for empty in (stage/'NSE'/'1d',stage/'NSE',stage):
                    try:empty.rmdir()
                    except OSError:pass
    return result
