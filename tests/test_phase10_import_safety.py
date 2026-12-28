import os
from pathlib import Path
import subprocess
import sys

import pytest


APP=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('module',('dashboard','src.dashboard.app'))
def test_import_leaves_journal_uninitialized(tmp_path,module):
    env=dict(os.environ,PYTHONPATH=str(APP),PYTHONDONTWRITEBYTECODE='1')
    script='''
import importlib
import sys
from pathlib import Path
from config import settings

base=Path(sys.argv[2])
settings.DATABASE_PATH=base/'journal.sqlite3'
settings.PROCESSED_DATA_DIR=base/'market'
settings.MANIFESTS_DIR=base/'manifests'
importlib.import_module(sys.argv[1])
assert not settings.DATABASE_PATH.exists(), 'import created a journal'
'''
    child=subprocess.run([sys.executable,'-B','-c',script,module,str(tmp_path)],capture_output=True,
                         text=True,encoding='utf-8',errors='replace',env=env,timeout=25)
    assert child.returncode==0,child.stderr[-2200:]
