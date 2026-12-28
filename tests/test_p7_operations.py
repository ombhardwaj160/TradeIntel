from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd
import pytest

from src.intelligence.daily import workflow
from src.intelligence.direction_shadow import official_return, ShadowLedger
from src.intelligence.reliability import canonical_candles


@pytest.mark.parametrize('symbol,vendor_close,exchange_close',
                         [('MGL',1085.199951171875,1085.20),('PCJEWELLER',14.15999984741211,14.16)])
def test_official_flat_precision(symbol,vendor_close,exchange_close):
    assert vendor_close<exchange_close
    assert official_return(exchange_close,exchange_close)==0
    assert official_return(exchange_close,exchange_close+.01)>0


def test_timeout_report_preserves_partial_steps(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,'home',lambda:tmp_path)
    run='daily_test'
    workflow.atomic_json(tmp_path/'checkpoints'/f'{run}.json',dict(id=run,started_at='2026-12-03T20:00:00+05:30',
        session='2026-12-03',steps={'predictions':{'recorded':998}},active_stage='direction_resolution'))
    workflow.timeout_report(run)
    pointer=json.loads((tmp_path/'latest_report.json').read_text())
    report=json.loads(Path(pointer['json_path']).read_text())
    assert report['status']=='timeout'
    assert report['steps']['predictions']['recorded']==998
    assert report['active_stage']=='direction_resolution'


def test_exact_forecast_cutoff(tmp_path):
    ledger=ShadowLedger(tmp_path/'shadow.sqlite3')
    row=dict(model_id='m',target='close_1',instrument='NSE:MGL',data_asof='2026-12-02 16:00+05:30',
             entry_due='2026-12-03 09:15+05:30',source_version='v',input_sha256='i',body={'p_up':.5})
    with pytest.raises(ValueError,match='cutoff'):
        ledger.record([row],{},now=pd.Timestamp('2026-12-03 09:00+05:30'))
    assert ledger.record([row],{},now=pd.Timestamp('2026-12-03 08:59:59+05:30'))==1
    assert ledger.record([row],{},now=pd.Timestamp('2026-12-03 08:59:59+05:30'))==0


def test_session_keys_preserve_ist_and_reject_nat():
    frame=pd.DataFrame(dict(timestamp=pd.to_datetime(['2026-12-01T18:30:00Z','2026-12-02T18:30:00Z']),
                            open=100,high=101,low=99,close=100,volume=1))
    assert canonical_candles(frame).index.to_list()==['2026-12-02','2026-12-03']
    frame.loc[0,'timestamp']=pd.NaT
    with pytest.raises(ValueError):canonical_candles(frame)
