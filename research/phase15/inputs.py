"""Verify existing receipts and read the exact Phase 11 archived evaluation panel."""
import json
import os
import sys
from datetime import datetime
from hashlib import file_digest
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
P11=WORK/'phase11'
APP=HERE.parents[1]
RUNTIME=Path(os.environ.get('TRADEINTEL_RUNTIME',str(APP/'runtime')))
ROOT=RUNTIME/'phase10'/'lab_a'/'phase15'
PROTOCOL=HERE/'MODEL_COLLABORATION_PROTOCOL.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,document):
    part=path.with_suffix('.partial')
    part.write_text(json.dumps(document,indent=2,allow_nan=False),encoding='utf-8')
    part.replace(path)


def digest(path):
    with Path(path).open('rb') as source:
        return file_digest(source,'sha256').hexdigest()


def verify(path,pin):
    path=Path(path)
    if digest(path)!=pin:
        raise ValueError(f'Artifact pin mismatch: {path}')
    return path


def check_time(protocol):
    deadline=datetime.fromisoformat(protocol['execution_deadline_ist'])
    if datetime.now(deadline.tzinfo)>=deadline:
        raise TimeoutError('Phase 15 research budget reached. Use the last completed checkpoint.')


def setup():
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS','OMP_THREAD_LIMIT'):
        os.environ[variable]='2'
    sys.path[:0]=[str(APP),str(P11)]
    from src.intelligence.research_job_guard import ResearchJob
    import psutil
    process=psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    return ResearchJob(4*2**30)


def load():
    import joblib
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from phase11_v3 import score_model
    from collaboration import validate_cohort

    protocol=read(PROTOCOL)
    check_time(protocol)
    approved=read(P11/'V3_TRAINING_RECEIPT.json')
    seal=read(verify(P11/'V3_MODEL_PROTOCOL.json',approved['protocol_sha256']))
    assert approved['protocol_sha256']=='97a08eea71a63e9acb8d1e06044e4e80d388d76c8b4ec6db01cc74e43fdcd942'
    fit=Path(approved['research_dir'])
    verify(fit/'attempts.jsonl',approved['journal_sha256'])
    panel=verify(seal['dataset']['path'],seal['dataset']['sha256'])
    assert approved['source_sha256']==seal['dataset']['sha256']
    parts=seal['evidence']['partitions']
    dates=parts['eval']['dates']
    assert max(parts['train']['dates'])<min(dates)
    assert max(dates)<'2024-06-24'
    v2=Path(read(WORK/'sunday_20261206'/'V2_RUN_RECEIPT.json')['run_directory'])
    for model,pin in seal['dataset']['v2'].items():
        verify(v2/('transform.json' if model=='transform' else f'{model}.joblib'),pin)
    transforms = {}
    fields = set()
    for name,pin in approved['artifact_hashes'].items():
        verify(fit/f'{name}.joblib',pin)
        path=fit/f'{name}_transform.json'
        transforms[name]=dict(spec=read(path),path=str(path),sha256=digest(path),artifact_sha256=pin)
        fields.update(transforms[name]['spec']['fields'])
    columns=sorted(fields|set(('exchange isin symbol series session slot trend volatility entry_day actual_1 '
        'origin_close negative_volatility20 adv20 entry_open entry_high entry_low entry_close entry_previous '
        'entry_volume execution_basis v2_ranker v2_ridge v2_lightgbm v2_xgboost v2_logistic_control '
        'signal_low_vol_liquidity signal_ranker_factor signal_low_volatility signal_low_downside '
        'signal_mean_reversion signal_momentum5 reject_extreme_sigma').split()))
    assert set(columns)<=set(pq.ParquetFile(panel).schema.names)
    frame=pd.read_parquet(panel,columns=columns,filters=[('session','in',dates)])
    keys=['session','exchange','isin','symbol','series']
    assert not frame.duplicated(keys).any()
    assert frame.session.isin(dates).all() and frame.entry_day.gt(frame.session).all()
    assert frame.loc[frame.actual_1.notna(),'entry_day'].max()<'2024-06-24'
    assert set(frame.session)==set(dates)
    archive=read(P11/'NSE_ARCHIVE_SLATE.json')['regular']
    next_session=dict(zip(archive,archive[1:]))
    assert frame.session.map(next_session).eq(frame.entry_day).all()
    target=frame[frame.actual_1.notna()]
    assert len(target)==approved['evaluation_stock_dates'] and target.execution_basis.all()
    np.testing.assert_allclose(target.entry_close/target.entry_open-1,target.actual_1,rtol=1e-12,atol=1e-12)
    frame=frame.sort_values(keys,kind='stable').reset_index(drop=True)
    for _,group in frame.groupby('session',sort=True):
        validate_cohort(group[['exchange','isin','symbol','series']].itertuples(index=False,name=None))
    for name,pin in approved['artifact_hashes'].items():
        check_time(protocol)
        transform=transforms[name]['spec']
        names=transform['fields']
        source=frame[names].replace([np.inf,-np.inf],np.nan).copy()
        source.loc[:,[field for field in names if transform['missing_features'][field]]]=np.nan
        normalized=(source.fillna(pd.Series(transform['median']))-pd.Series(transform['center']))/pd.Series(transform['scale'])
        matrix=np.column_stack([normalized[names],source[names].isna()]).astype(np.float32)
        frame[name]=score_model(name,joblib.load(fit/f'{name}.joblib'),matrix,seal['models'][name]['class'])
    frame['zero_return']=0.
    frame['always_up']=1.
    frame['always_not_up']=0.
    frame['train_prevalence']=approved['training_prevalence']
    prod=read(RUNTIME/'phase6'/'LATEST_RESEARCH.json')
    xgb=prod['models']['close_1']
    verify(xgb['path'],xgb['sha256'])
    incumbent=RUNTIME/'phase3'/'challengers'/'alpha_1d_20261129T040637_29332d'
    incumbent_pins=read(incumbent/'integrity.json')
    for path,pin in incumbent_pins.items():
        verify(incumbent/path,pin)
    provenance=dict(panel_sha256=seal['dataset']['sha256'],v3_protocol_sha256=approved['protocol_sha256'],
                    v2=seal['dataset']['v2'],v3={name:{k:v for k,v in row.items() if k!='spec'} for name,row in transforms.items()},
                    original_incumbent=dict(available=True,target='close-to-close',files_verified=len(incumbent_pins)),
                    production_xgb=dict(available=True,target='close-to-close',sha256=xgb['sha256']),
                    excluded_v2_residual='different target',
                    volatility='lagged statistical low-volatility/downside factors present; no verified same-target volatility forecast artifact')
    return frame,dates,archive,provenance


def prepare():
    job=setup()
    frame,dates,archive,provenance=load()
    ROOT.mkdir(parents=True,exist_ok=True)
    out=ROOT/'frozen_input_predictions.parquet'
    temporary=out.with_suffix('.partial')
    frame.to_parquet(temporary,index=False,compression='zstd')
    temporary.replace(out)
    write(HERE/'INPUT_RECEIPT.json',dict(path=str(out),sha256=digest(out),protocol_sha256=digest(PROTOCOL),
        dates=dates,rows=len(frame),labelled=int(frame.actual_1.notna().sum()),provenance=provenance,job=job.status()))
    print(f'Verified and cached frozen inference for {len(frame):,} rows on {len(dates)} dates.',flush=True)


if __name__=='__main__':
    prepare()
