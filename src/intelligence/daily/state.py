from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,sqlite3
from src.quant.control import runtime


def home():
    path=runtime()/'daily';path.mkdir(parents=True,exist_ok=True);return path


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False,default=str),encoding='utf-8');os.replace(temp,path)


class BusyError(RuntimeError):pass


class ResearchLock:
    """OS-owned byte lock: atomic across UI workers, tasks, and manual runs."""
    def __init__(self,path=None):self.path=Path(path or runtime()/'research.lock');self.file=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);self.file=self.path.open('a+b')
        if os.name=='nt':
            import msvcrt
            if os.fstat(self.file.fileno()).st_size==0:self.file.write(b'0');self.file.flush()
            self.file.seek(0)
            try:msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:self.file.close();self.file=None;raise BusyError('Another research job owns the global lock')
        else:
            import fcntl
            try:fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError:self.file.close();self.file=None;raise BusyError('Another research job owns the global lock')
        return self
    def __exit__(self,*args):
        if self.file:
            if os.name=='nt':
                import msvcrt
                self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            self.file.close();self.file=None


def event(run,stage,body):
    payload=json.dumps(body,sort_keys=True,default=str,allow_nan=False)
    with sqlite3.connect(home()/'workflow.sqlite3',timeout=30) as c:
        c.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,run TEXT NOT NULL,stage TEXT NOT NULL,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_events_{op} BEFORE {op} ON events BEGIN SELECT RAISE(ABORT,'immutable daily event'); END")
        c.execute('INSERT INTO events(run,stage,created_at,body,sha256) VALUES(?,?,?,?,?)',(run,stage,datetime.now(timezone.utc).isoformat(),payload,hashlib.sha256(payload.encode()).hexdigest()))


def last_stage(stage):
    path=home()/'workflow.sqlite3'
    if not path.exists():return None
    with sqlite3.connect(path) as c:
        row=c.execute('SELECT body FROM events WHERE stage=? ORDER BY id DESC LIMIT 1',(stage,)).fetchone()
    return json.loads(row[0]) if row else None
