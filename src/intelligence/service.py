"""Lightweight dashboard reads; model training stays in a bounded worker."""
import json,re
import hashlib
from pathlib import Path
import pandas as pd
from src.intelligence.paths import ResearchPaths


def reports():
    root=ResearchPaths.default().prepare().root/'artifacts';out=[]
    for file in root.glob('*/report.json'):
        try:
            r=json.loads(file.read_text(encoding='utf-8'));r['folder']=str(file.parent);out.append(r)
        except (ValueError,OSError):continue
    return sorted(out,key=lambda r:r.get('created_at',''),reverse=True)


def latest_forward(horizon=5):
    for report in reports():
        file=Path(report['folder'])/'latest_predictions.parquet'
        if report.get('horizon')==horizon and file.is_file():
            pointer=Path(report['folder'])/'latest_snapshot.json'
            if pointer.exists():
                metadata=json.loads(pointer.read_text(encoding='utf-8'));candidate=(Path(report['folder'])/metadata['file']).resolve()
                if not candidate.is_relative_to(Path(report['folder']).resolve()) or hashlib.sha256(candidate.read_bytes()).hexdigest()!=metadata['sha256']:raise ValueError('Forward snapshot integrity check failed')
                file=candidate;report=dict(report,model_trained_at=report['created_at'],created_at=metadata['created_at'],data_asof=metadata['data_asof'])
            base=pd.read_parquet(file);extras=[]
            for extra in (ResearchPaths.default().root/'stock_predictions').glob(f'*_{horizon}d.parquet'):
                row=pd.read_parquet(extra)
                if len(row) and row.model_id.iloc[0]==report['id'] and row.origin_time.iloc[0]==base.origin_time.max():extras.append(row)
            if extras:base=pd.concat([base,*extras],ignore_index=True).drop_duplicates('instrument',keep='last')
            base['direction_available']=bool(base.expected_close_return.max()-base.expected_close_return.min()>1e-6)
            return base,report
    return pd.DataFrame(),None


def study(horizon=5):
    return next((r for r in reports() if r.get('horizon')==horizon and 'folds' in r),None)


def load_panel(horizon=5):
    return pd.read_parquet(ResearchPaths.default().root/'panels'/f'panel_{horizon}d.parquet')
