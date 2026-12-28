"""Bounded, predefined research tasks; never executes prompts or generated code."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,sqlite3,time,uuid
from src.intelligence.selective.data import root
from src.intelligence.engine import write_json

OPERATIONS={'analyse','resume_horizon','intake','snapshot'}


def stop():
    path=root()/'worker_stop.flag';path.write_text(datetime.now(timezone.utc).isoformat());return True


def _record(ident,body):
    with sqlite3.connect(root()/'controlled_research.sqlite3') as c:
        c.execute('CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_runs_{op} BEFORE {op} ON runs BEGIN SELECT RAISE(ABORT,'immutable research run'); END")
        payload=json.dumps(body,sort_keys=True,allow_nan=False)
        c.execute('INSERT INTO runs VALUES(?,?,?,?)',(ident,datetime.now(timezone.utc).isoformat(),payload,hashlib.sha256(payload.encode()).hexdigest()))


def run(request):
    operation=request.get('operation','analyse')
    if operation not in OPERATIONS:raise ValueError('Only predefined Phase 4 operations are allowed')
    if any(k in request for k in ('code','command','shell','parameters','features','promote','approve')):raise ValueError('Self-modification and promotion are not research-worker operations')
    horizon=int(request.get('horizon',1))
    if horizon not in (1,3,5,10,20,60):raise ValueError('Unsupported Phase 4 horizon')
    lock=root()/'worker.lock';root().mkdir(parents=True,exist_ok=True)
    try:descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        from src.quant.control import process_alive
        try:alive=process_alive(int(lock.read_text()))
        except (ValueError,OSError):alive=True
        if alive:raise ValueError('A Phase 4 worker is already active')
        lock.unlink();descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    ident='selective_'+uuid.uuid4().hex;start=time.monotonic();policy=root()/'phase4_policy.json'
    body=dict(id=ident,operation=operation,horizon=horizon,policy_hash=hashlib.sha256(policy.read_bytes()).hexdigest(),automatic_promotion=False,live_execution=False,budget_inr=0,status='failed')
    try:
        if (root()/'worker_stop.flag').exists():
            body.update(status='stopped',reason='Stop requested; use the dashboard Resume button to clear the stop request')
        elif operation=='analyse':
            from src.intelligence.selective.evidence import summarize
            from src.intelligence.selective.errors import analyse_matured
            from src.intelligence.data import MarketArchive
            from src.intelligence.selective.ledger import resolve,scorecard
            archive=MarketArchive();result=summarize();errors=analyse_matured(archive);resolved=resolve(archive)
            body.update(status='completed',completed_horizons=result['completed_horizons'],completed_specialists=result['completed_specialists'],hypotheses=result['hypotheses'],errors=errors,selective_forward=scorecard(),outcome_resolution=resolved)
        elif operation=='resume_horizon':
            from src.intelligence.selective.engine import run_batch
            result=run_batch(horizons=[horizon],specialists=False)
            body.update(status='completed',trial=result[0]['id'],qualified=False)
        elif operation=='intake':
            from src.intelligence.selective.intake import collect
            result=collect();body.update(status='completed',snapshots=len(result['records']),unavailable=len(result['failures']))
        else:
            from src.intelligence.selective.production import refresh
            result=refresh(horizon);body.update(status='completed',snapshot=result)
        # Extension proposals stop after three failures. This batch is fixed;
        # it is never silently extended or selected again from observed tests.
        body['next_experiment']='No automatic extension. A separately declared protocol and independent future data are needed before more accuracy claims.'
        body['extension_stopping_rule']=dict(maximum_consecutive_unhelpful=3,automatic_extension_enabled=False)
        return body
    except Exception as exc:
        body.update(error=f'{type(exc).__name__}: {str(exc)[:700]}');raise
    finally:
        body['seconds']=round(time.monotonic()-start,3);_record(ident,body);write_json(root()/'reports/LAST_CONTROLLED_CYCLE.json',body);lock.unlink(missing_ok=True)


def resume():
    (root()/'worker_stop.flag').unlink(missing_ok=True)
