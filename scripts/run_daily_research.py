"""Windows task entry point with early startup and terminal receipts."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback
import uuid

PROJECT = Path(__file__).resolve().parents[1]
_cfg = PROJECT / 'config' / 'quant_runtime.json'
_default_rt = json.loads(_cfg.read_text(encoding='utf-8'))['runtime'] if _cfg.is_file() else str(PROJECT / 'runtime')
RUNTIME = Path(os.environ.get('TRADEINTEL_RUNTIME', _default_rt))
DAILY = RUNTIME / 'daily'
IST = timezone(timedelta(hours=5, minutes=30))


def save(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(body, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def new_receipt(now):
    ident = 'daily_' + now.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    body = dict(id=ident, status='started', started_at=now.isoformat(), acquired_lock=False, pid=os.getpid(),
                executable=sys.executable, working_directory=str(Path.cwd()), project=str(PROJECT))
    path = DAILY / 'launches' / (ident + '.json')
    try:
        save(path, body)
    except OSError:
        path = Path(tempfile.gettempdir()) / 'TradeIntel' / 'launches' / path.name
        body['fallback'] = 'Primary launch receipt unavailable'
        save(path, body)
    return path, body


def reconcile_launches(directory, current, psutil):
    for path in sorted(directory.glob('daily_*.json'))[-20:]:
        if path == current:
            continue
        try:
            body = json.loads(path.read_text(encoding='utf-8'))
            if body['status'] not in ('started', 'lock_acquired'):
                continue
            alive = False
            try:
                process = psutil.Process(body['pid'])
                # An older receipt without a process epoch can still belong to a live startup.
                epoch = body.get('process_epoch')
                alive = epoch is None or abs(process.create_time() - epoch) < .02
            except psutil.NoSuchProcess:
                pass
            if not alive:
                body.update(status='interrupted', observed_ended_at=datetime.now(timezone.utc).isoformat())
                save(path, body)
        except (OSError, ValueError, KeyError, psutil.AccessDenied):
            continue


def summary(result):
    steps = result.get('steps', {})
    names = ('new_predictions', 'direction_publication', 'direction_controls', 'direction_resolution', 'profit_resolution')
    return {name: {key: value for key, value in steps[name].items()
                   if key in ('recorded', 'resolved', 'pending', 'blocked', 'deferred', 'error', 'reason')}
            for name in names if name in steps}


def main():
    if len(sys.argv) > 1:
        raise ValueError('Daily research does not accept past-session or arbitrary-code arguments')
    path, receipt = new_receipt(datetime.now(timezone.utc))
    run_id = receipt['id']

    from_workflow = None
    terminal = threading.Lock()
    finished = False
    timed_out = False

    def timeout():
        nonlocal timed_out
        with terminal:
            if finished:
                return
            timed_out = True
        try:
            save(path, dict(receipt, status='timeout', exit_code=124, finished_at=datetime.now(timezone.utc).isoformat()))
            if from_workflow:
                report = from_workflow(run_id)
                save(DAILY / 'logs' / 'timeout.json', dict(status='timeout', run=run_id, report=report))
        finally:
            os._exit(124)

    timer = threading.Timer(2400, timeout)
    timer.daemon = True
    timer.start()
    try:
        sys.path.insert(0, str(PROJECT))
        os.chdir(PROJECT)
        os.environ.update(TEMP=str(RUNTIME / 'tmp'), TMP=str(RUNTIME / 'tmp'), PYTHONDONTWRITEBYTECODE='1',
                          OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
                          HF_HUB_DISABLE_TELEMETRY='1', OTEL_SDK_DISABLED='true')
        (DAILY / 'tmp').mkdir(parents=True, exist_ok=True)
        logs = DAILY / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        log = (logs / ('daily_' + datetime.now(IST).strftime('%Y%m%d') + '.log')).open('a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stderr = log
        import psutil
        process = psutil.Process()
        receipt['process_epoch'] = process.create_time()
        save(path, receipt)
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        from src.intelligence.daily.workflow import run, timeout_report
        from_workflow = timeout_report

        def acquired():
            receipt.update(status='lock_acquired', acquired_lock=True)
            save(path, receipt)
            reconcile_launches(path.parent, path, psutil)

        result = run(run_id, on_lock=acquired)
        status = result['status']
        code = 0 if status in ('completed', 'completed_with_gaps') else 75
        receipt.update(status=status, exit_code=code, steps=summary(result), session=result.get('session'),
                       checkpoint=str(DAILY / 'checkpoints' / (run_id + '.json')) if receipt['acquired_lock'] else None)
        print(json.dumps(dict(id=run_id, status=status, steps=list(result['steps']))), flush=True)
    except Exception as error:
        code = 75
        receipt.update(status='application_error', exit_code=code, error_type=type(error).__name__)
        if sys.stderr is not None:
            traceback.print_exc()
    finally:
        timer.cancel()
        with terminal:
            if not timed_out:
                receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
                save(path, receipt)
                finished = True
    return code


def command_line():
    if len(sys.argv) <= 1:
        return main()
    path, receipt = new_receipt(datetime.now(timezone.utc))
    save(path, dict(receipt, status='invalid_arguments', exit_code=2,
                    finished_at=datetime.now(timezone.utc).isoformat()))
    return 2


if __name__ == '__main__':
    raise SystemExit(command_line())
