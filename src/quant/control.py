"""Bounded subprocess jobs and observable optional dependency status."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from config.settings import BASE_DIR
from src.quant.core import canonical

DEFAULT_RUNTIME = BASE_DIR / "runtime"


def runtime():
    env_runtime = os.environ.get("TRADEINTEL_RUNTIME")
    if env_runtime:
        path = Path(env_runtime)
    else:
        config = BASE_DIR / "config/quant_runtime.json"
        path = Path(json.loads(config.read_text(encoding="utf-8"))["runtime"]) if config.is_file() else DEFAULT_RUNTIME
    path.mkdir(parents=True, exist_ok=True)
    return path


def worker_python():
    return runtime()/'ml-env/Scripts/python.exe'


def qlib_python():
    return runtime()/'qlib-env/Scripts/python.exe'


def start_job(request):
    from src.intelligence.daily.state import ResearchLock
    with ResearchLock():pass
    root=runtime();jobs=root/'jobs';jobs.mkdir(exist_ok=True)
    # One heavy task at a time; a process crash is detectable, not a permanent lock.
    for folder in jobs.iterdir():
        meta=folder/'job.json'
        if meta.is_file() and not (folder/'result.json').exists():
            record=json.loads(meta.read_text(encoding='utf-8'))
            if process_alive(record['pid']): raise ValueError('Another research job is running; allow it to finish first')
    executable=qlib_python() if request.get('action')=='qlib' else worker_python()
    if not executable.is_file(): raise ValueError('Required isolated worker environment is unavailable; see setup instructions')
    ident=uuid.uuid4().hex;folder=jobs/ident;folder.mkdir()
    request=dict(request,artifact_dir=str(root/'artifacts'))
    (folder/'request.json').write_text(canonical(request),encoding='utf-8')
    env=os.environ.copy()
    env.update(TEMP=str(root/'tmp'),TMP=str(root/'tmp'),HF_HOME=str(root/'cache/huggingface'),TORCH_HOME=str(root/'cache/torch'),PYTHONDONTWRITEBYTECODE='1',HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='2',OTEL_SDK_DISABLED='true',MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING='false',MLFLOW_DISABLE_AGENT_HINT='1')
    for p in ('tmp','cache','artifacts'): (root/p).mkdir(exist_ok=True)
    intelligence=request.get('action') in ('shared_study','forward_refit','refresh_research_data','resolve_forward','download_symbol','alpha_cycle','selective_cycle')
    module='src.intelligence.worker' if intelligence else 'src.quant.worker'
    with (folder/'worker.log').open('wb') as log:
        process=subprocess.Popen([str(executable),'-B','-m',module,'--input',str(folder/'request.json'),'--output',str(folder/'result.json')],
                                 cwd=BASE_DIR,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (folder/'job.json').write_text(canonical(dict(id=ident,pid=process.pid,created=datetime.now(timezone.utc).isoformat(),request=request)),encoding='utf-8')
    return ident


def process_alive(pid):
    try:
        import psutil
        process=psutil.Process(pid)
        return process.is_running() and process.status()!=psutil.STATUS_ZOMBIE and 'python' in process.name().lower()
    except Exception: return False


def job_status(ident):
    if not ident.isalnum() or len(ident)!=32: raise ValueError('Invalid job ID')
    folder=runtime()/'jobs'/ident
    if (folder/'result.json').is_file(): return json.loads((folder/'result.json').read_text(encoding='utf-8'))
    record=json.loads((folder/'job.json').read_text(encoding='utf-8'))
    alive=process_alive(record['pid'])
    intelligence=record['request'].get('action') in ('shared_study','forward_refit','refresh_research_data','resolve_forward','download_symbol','alpha_cycle','selective_cycle')
    limit=2700 if intelligence else 360
    if alive and (datetime.now(timezone.utc)-datetime.fromisoformat(record['created'])).total_seconds()>limit:
        import psutil
        process=psutil.Process(record['pid'])
        if any(m in ' '.join(process.cmdline()) for m in ('src.quant.worker','src.intelligence.worker')): process.terminate()
        return dict(ok=False,error=f'Research exceeded its {limit//60}-minute resource limit')
    return dict(running=alive,error=None if alive else 'Worker stopped before producing a result. Inspect the job log for Windows policy or dependency errors.')


def reports(instrument=None):
    rows=[]
    for p in (runtime()/'artifacts').glob('*/report.json'):
        try:
            value=json.loads(p.read_text(encoding='utf-8'))
            if 'run_id' in value and (instrument is None or value['instrument']==instrument): rows.append(value)
        except (ValueError,KeyError): continue
    return sorted(rows,key=lambda r:r['created_at'],reverse=True)


def optional_reports(instrument):
    rows=[]
    for p in (runtime()/'artifacts').glob('*/report.json'):
        value=json.loads(p.read_text(encoding='utf-8'))
        if value.get('instrument')==instrument and value.get('model') in ('LSTM','Chronos-Bolt Tiny','FinBERT'):
            rows.append(value)
    return sorted(rows,key=lambda r:r['created_at'],reverse=True)
