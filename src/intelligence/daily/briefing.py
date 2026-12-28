"""Run the optional briefing in a bounded process owned by the daily worker."""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from src.intelligence.daily.state import atomic_json


def _win_job(pid):
    """Attach the waiting child before it can touch the shared runtime."""
    class BasicLimits(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                    ('flags', wintypes.DWORD), ('min_ws', ctypes.c_size_t),
                    ('max_ws', ctypes.c_size_t), ('processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
                    ('scheduling', wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('basic', BasicLimits), ('io_counters', ctypes.c_uint64 * 6),
                    ('memory', ctypes.c_size_t * 4)]

    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    api.OpenProcess.restype = wintypes.HANDLE
    api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        config = ExtendedLimits()
        config.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not api.SetInformationJobObject(job, 9, ctypes.byref(config), ctypes.sizeof(config)):
            raise ctypes.WinError(ctypes.get_last_error())
        process = api.OpenProcess(0x101, False, pid)  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not api.AssignProcessToJobObject(job, process):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            api.CloseHandle(process)
    except OSError:
        api.CloseHandle(job)
        raise
    return lambda: api.CloseHandle(job)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sample(proc=None):
    state = dict(observed_at=_utc())
    ram = psutil.virtual_memory()
    state['available_ram_mib'] = round(ram.available / 1024**2, 1)
    battery = psutil.sensors_battery()
    if battery is not None:
        state['on_ac_power'] = battery.power_plugged
        state['battery_pct'] = battery.percent
    if proc is not None:
        try:
            rss = proc.memory_info()
            state['rss_mib'] = round(rss.rss / 1024**2, 1)
            state['peak_rss_mib'] = round(getattr(rss, 'peak_wset', rss.rss) / 1024**2, 1)
        except psutil.Error:
            pass
    return state


def _supervise(command, receipt, log, deadline, result_path, cwd=None):
    started = time.monotonic()
    diag = dict(status='starting', parent_pid=os.getpid(), started_at=_utc(),
                log=log.as_posix(), host_start=_sample(psutil.Process()))
    atomic_json(receipt, diag)
    child = None
    close_job = None
    try:
        with log.open('ab', buffering=0) as output:
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, cwd=cwd,
                                     creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            diag['worker_pid'] = child.pid
            close_job = _win_job(child.pid)
            proc = psutil.Process(child.pid)
            diag.update(status='running', worker_creation_epoch=proc.create_time(), worker_start=_sample(proc))
            atomic_json(receipt, diag)
            child.stdin.write(b'go\n')
            child.stdin.close()
            next_sample = started + 15
            while child.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    diag.update(status='timeout', error='Optional briefing used its allotted time')
                    break
                try:
                    child.wait(timeout=min(2, remaining))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= next_sample:
                        diag['worker_last_sample'] = _sample(proc)
                        atomic_json(receipt, diag)
                        next_sample = time.monotonic() + 15
            if diag['status'] != 'timeout':
                if child.returncode != 0:
                    diag.update(status='worker_failed', error='Briefing worker exited before committing its result')
                else:
                    result = json.loads(result_path.read_text(encoding='utf-8'))
                    if result.get('status') not in ('completed', 'completed_with_gaps', 'deferred'):
                        raise ValueError('Invalid briefing result')
                    diag['status'] = result['status']
    except Exception as exc:
        diag.update(status='worker_failed', error=f'{type(exc).__name__}: {exc}'[:400])
    finally:
        if close_job:
            close_job()
        if child is not None:
            if child.poll() is None:
                try:
                    child.kill()
                except OSError:
                    pass
            try:
                code = child.wait(timeout=3)
                diag.update(worker_exit_code=code, worker_exit_hex=f'0x{code & 0xffffffff:08X}')
            except subprocess.TimeoutExpired:
                diag.update(status='worker_failed', error='Briefing worker exit not confirmed')
            if child.stdin is not None:
                child.stdin.close()
        diag.update(finished_at=_utc(), elapsed_seconds=round(time.monotonic()-started, 2))
        atomic_json(receipt, diag)
    if 'error' in diag:
        return dict(status='completed_with_gaps', error=diag['error'], worker_status=diag['status'], diagnostic=str(receipt))
    return dict(result, diagnostic=str(receipt))


def run(runtime, session, deadline, steps, run_id):
    folder = Path(runtime) / 'daily/briefing_workers' / run_id
    request, result = folder/'request.json', folder/'result.json'
    names = ('official_data', 'direction_resolution', 'scorecards_and_errors', 'disclosures',
             'new_predictions', 'direction_scorecard', 'profit_resolution')
    context = {key: steps[key] for key in names if key in steps}
    context['publication_errors'] = {key: value['error'] for key,value in steps.items() if value.get('error')}
    atomic_json(request, dict(runtime=str(runtime), session=str(session), deadline=deadline, steps=context))
    python = Path(sys.executable).with_name('python.exe')
    command = [str(python), '-B', '-X', 'faulthandler', '-u', '-m',
               'src.intelligence.daily.briefing', str(request), str(result)]
    return _supervise(command, folder/'diagnostic.json', folder/'worker.log', deadline, result,
                      cwd=Path(__file__).resolve().parents[3])


if __name__ == '__main__':
    if sys.stdin.buffer.readline() != b'go\n':
        raise SystemExit(2)
    from datetime import date
    from src.intelligence.p7_daily import run as briefing

    request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    atomic_json(sys.argv[2], briefing(request['runtime'], date.fromisoformat(request['session']),
                                    request['deadline'], request['steps']))
