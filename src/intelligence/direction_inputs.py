"""Signed, current-session challenger inputs; no historical prediction backfill."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,time
import pandas as pd
from src.intelligence.daily.features import build,horizon_inputs


def build_current(runtime,archive,calendar,session,deadline):
    root=Path(runtime);folder=root/'phase6/inputs'/str(session);folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'daily/frozen_evaluation.json').read_text());market,_=archive.load('NSE:NIFTY50');globals_={};missing=[]
    for key in ['us_ret1','us_ret5','vix_change','fx_ret1']:
        marker=root/'daily/global'/(key+'.json')
        if marker.exists():
            p=Path(json.loads(marker.read_text())['path']);globals_[key]=pd.read_parquet(p)
        else:missing.append(key)
    frame,quality=build(archive,manifest['universe'],market,globals_,session,deadline);inputs=horizon_inputs(frame,1,calendar,session)
    if not calendar.entry_window(session,datetime.now(__import__('zoneinfo').ZoneInfo('Asia/Kolkata')))['can_predict']:raise ValueError('Entry opened during feature preparation')
    temporary=folder/('building_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.tmp');inputs.to_parquet(temporary,index=False);sha=hashlib.sha256(temporary.read_bytes()).hexdigest();path=folder/(sha+'.parquet')
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('Immutable phase6 input checksum changed')
        temporary.unlink()
    else:temporary.replace(path)
    record=dict(session=str(session),created_at=datetime.now(timezone.utc).isoformat(),input_snapshot_path=str(path),input_snapshot_sha256=sha,rows=len(inputs),quality=quality,missing_global_features=missing,source='New corrected data vintage for previously unforecasted stocks; original snapshots and predictions retained')
    pointer=root/'phase6/LATEST_INPUTS.json';pointer.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8');return record
