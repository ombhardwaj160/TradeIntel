import sqlite3

import pandas as pd

from src.intelligence.selective.ledger import conflict_reason, latest_mature_origin, resolution_rows


def test_latest_entry_is_mature_at_the_existing_ist_gate():
    days = pd.DatetimeIndex(['2026-12-01T10:30:00Z', '2026-12-02T10:30:00Z', '2026-12-03T10:30:00Z'])
    assert latest_mature_origin(days, pd.Timestamp('2026-12-04T07:59:59+05:30')) == '2026-12-01'
    assert latest_mature_origin(days, pd.Timestamp('2026-12-04T08:00:00+05:30')) == '2026-12-02'


def test_priority_cohort_precedes_backlog_and_excludes_resolved_rows():
    with sqlite3.connect(':memory:') as db:
        db.executescript('''CREATE TABLE forecasts(id,horizon,data_asof); CREATE TABLE outcomes(prediction_id);''')
        db.executemany('INSERT INTO forecasts VALUES(?,?,?)', [('other',3,'2026-12-02'),('first',1,'2026-12-02'),
            ('second',1,'2026-12-02'),('done',1,'2026-12-02'),('older',1,'2026-12-01')])
        db.execute("INSERT INTO outcomes VALUES('done')")
        priority, backlog = resolution_rows(db,'2026-12-02',2,0,False)
        assert [r[1] for r in priority] == ['second','first']
        assert [r[1] for r in backlog] == ['other','older']
        assert not resolution_rows(db,'2026-12-02',0,0,True)[1]


def test_conflicts_distinguish_frozen_input_volume_and_execution_price():
    proof = dict(reason='Original input prefix changed',reconciliation=dict(category='changed_ohlcv',changed_columns={'volume':3,'close':0}))
    assert conflict_reason(proof,'2026-12-02') == 'Original input prefix: volume revised'
    proof = dict(reason='Independent NSE verification unavailable or failed',official=dict(errors=[{'session':'2026-12-03','columns':['open']}]))
    assert conflict_reason(proof,'2026-12-02') == 'Official execution window price/OHLCV disagreement'
