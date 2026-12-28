"""Strict shared contracts for provenance, decisions and immutable predictions."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import sqlite3
import uuid

UTC = timezone.utc


def instant(value):
    value = datetime.fromisoformat(value.replace('Z', '+00:00')) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError('An explicit timezone is required')
    return value.astimezone(UTC)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class EvidenceStore:
    """Separate additive database; never changes legacy paper journal tables.

    Triggers protect against accidental changes through this application. A user
    with filesystem/SQLite administration access can still replace a local DB.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript('''
                CREATE TABLE IF NOT EXISTS events(
                  id TEXT PRIMARY KEY, kind TEXT NOT NULL, instrument TEXT NOT NULL,
                  asof TEXT NOT NULL, published TEXT NOT NULL, known TEXT NOT NULL,
                  source TEXT NOT NULL, payload TEXT NOT NULL, hash TEXT NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS predictions(
                  id TEXT PRIMARY KEY, created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f+00:00','now')),
                  mode TEXT NOT NULL CHECK(mode IN ('live','replay')), origin TEXT NOT NULL,
                  due TEXT NOT NULL, instrument TEXT NOT NULL, model TEXT NOT NULL,
                  payload TEXT NOT NULL, hash TEXT NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS outcomes(
                  prediction_id TEXT PRIMARY KEY REFERENCES predictions(id),
                  recorded TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f+00:00','now')),
                  asof TEXT NOT NULL, payload TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS governance(
                  id TEXT PRIMARY KEY, created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f+00:00','now')),
                  action TEXT NOT NULL, model TEXT NOT NULL, payload TEXT NOT NULL);
            ''')
            for table in ('events', 'predictions', 'outcomes', 'governance'):
                for op in ('UPDATE', 'DELETE'):
                    c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{op.lower()} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append-only table'); END")

    def connect(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA foreign_keys=ON')
        return c

    def event(self, kind, instrument, asof, published, source, payload):
        now = datetime.now(UTC)
        asof, published = instant(asof), instant(published)
        if not source.strip() or published > now or asof > now or asof > published:
            raise ValueError('Invalid source or future/publication chronology')
        record = dict(kind=kind, instrument=instrument, asof=asof.isoformat(), published=published.isoformat(), source=source, payload=payload)
        # Re-downloading an unchanged daily fact must not create a second
        # observation just because its first-known/publication proxy is now.
        ident = digest({k:v for k,v in record.items() if k!='published'})
        with self.connect() as c:
            existing=c.execute('SELECT id FROM events WHERE kind=? AND instrument=? AND asof=? AND source=? AND payload=? LIMIT 1',
                               (kind,instrument,asof.isoformat(),source,canonical(payload))).fetchone()
            if existing: return existing['id']
            c.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?,?)',
                      (ident, kind, instrument, asof.isoformat(), published.isoformat(), now.isoformat(), source, canonical(payload), digest(record)))
        return ident

    def events(self, kind, instrument, at):
        stamp = instant(at).isoformat()
        with self.connect() as c:
            rows = c.execute('SELECT * FROM events WHERE kind=? AND instrument=? AND published<=? AND known<=? AND asof<=? ORDER BY asof,known', (kind, instrument, stamp, stamp, stamp)).fetchall()
        return [dict(r, payload=json.loads(r['payload'])) for r in rows]

    def record_prediction(self, instrument, model, origin, due, payload, mode='live'):
        origin, due, now = instant(origin), instant(due), datetime.now(UTC)
        if mode not in ('live','replay') or due <= origin or origin > now:
            raise ValueError('Invalid prediction clock')
        if mode == 'live' and due <= now:
            raise ValueError('Historical forecasts belong in replay, never the live scorecard')
        probs = payload.get('probabilities')
        if probs is not None and (len(probs) != 3 or any(not math.isfinite(p) or p < 0 or p > 1 for p in probs) or abs(sum(probs)-1) > 1e-6):
            raise ValueError('Expected down/flat/up probabilities summing to one')
        if payload.get('reference_price', 0) <= 0:
            raise ValueError('Observed positive reference price is required')
        record = dict(instrument=instrument, model=model, origin=origin.isoformat(), due=due.isoformat(), payload=payload, mode=mode)
        ident = digest(record)
        with self.connect() as c:
            c.execute('INSERT OR IGNORE INTO predictions(id,mode,origin,due,instrument,model,payload,hash) VALUES(?,?,?,?,?,?,?,?)', (ident, mode, origin.isoformat(), due.isoformat(), instrument, model, canonical(payload), ident))
        return ident

    def resolve(self, prediction_id, asof, observed_close, source):
        now, asof = datetime.now(UTC), instant(asof)
        if not source or not math.isfinite(observed_close) or observed_close <= 0 or asof > now:
            raise ValueError('A past, sourced, positive observed close is required')
        with self.connect() as c:
            row = c.execute('SELECT * FROM predictions WHERE id=?', (prediction_id,)).fetchone()
            if not row or asof != instant(row['due']) or instant(row['due']) > now:
                raise ValueError('Resolve only the exact matured target bar; never a later convenient price')
            ref = json.loads(row['payload'])['reference_price']
            payload = dict(close=observed_close, return_pct=100*(observed_close/ref-1), source=source)
            c.execute('INSERT INTO outcomes(prediction_id,asof,payload,hash) VALUES(?,?,?,?)', (prediction_id, asof.isoformat(), canonical(payload), digest(payload)))

    def predictions(self, mode='live'):
        with self.connect() as c:
            rows = c.execute('SELECT p.*,o.payload AS outcome FROM predictions p LEFT JOIN outcomes o ON o.prediction_id=p.id WHERE mode=? ORDER BY p.created DESC', (mode,)).fetchall()
        return [dict(r, payload=json.loads(r['payload']), outcome=json.loads(r['outcome']) if r['outcome'] else None) for r in rows]

    def govern(self, action, model, payload):
        if action not in ('retrain_proposal','challenger','promote','retire'):
            raise ValueError('Unknown governance action')
        if action == 'promote' and (not payload.get('validation_passed') or not payload.get('approved_by_user') or not payload.get('comparison_id')):
            raise ValueError('Promotion requires validated comparison and explicit user approval')
        with self.connect() as c:
            c.execute('INSERT INTO governance(id,action,model,payload) VALUES(?,?,?,?)', (uuid.uuid4().hex, action, model, canonical(payload)))


def decide(evidence, held=False):
    """Conservative long-only paper decision. Missing evidence never means BUY."""
    required = ('fresh','verified_data','calibrated','validated_oos','costs_verified','trigger_confirmed','adjustments_verified')
    messages={'fresh':'Prices are not from the latest completed session',
              'verified_data':'Sourced price history and its checksum are not verified',
              'calibrated':'Probability calibration has not been checked',
              'validated_oos':'Out-of-sample results do not establish a trading edge',
              'costs_verified':'Your brokerage and charge assumptions need verification',
              'trigger_confirmed':'The entry candle has not confirmed the trigger',
              'adjustments_verified':'Split and dividend adjustment is not verified'}
    reasons = [messages[key] for key in required if not evidence.get(key)]
    probs = evidence.get('probabilities')
    if not probs or len(probs) != 3 or any(not math.isfinite(p) or p<0 or p>1 for p in probs) or abs(sum(probs)-1)>1e-6:
        reasons.append('Calibrated direction probabilities are unavailable')
    if evidence.get('independent_samples',0) < 60: reasons.append('Fewer than 60 independent out-of-sample observations')
    if evidence.get('expected_net_pct',-1) <= 0: reasons.append('Expected return after charges is not positive')
    if evidence.get('net_edge_lower_pct',-1) <= 0: reasons.append('Lower confidence bound on net edge is not positive')
    if evidence.get('risk_reward',0) < 2: reasons.append('Risk-to-reward is below 2')
    if reasons: return {'decision':'HOLD' if held else 'NO TRADE','reasons':reasons}
    if probs[0] >= .65:
        return {'decision':'SELL' if held else 'NO TRADE','reasons':['Downside evidence favours exiting an existing long; new short positions are disabled']}
    if probs[2] >= .65:
        return {'decision':'HOLD' if held else 'BUY','reasons':['Data, validation, calibration, cost and trigger gates passed for a paper long']}
    return {'decision':'HOLD' if held else 'NO TRADE','reasons':['Direction confidence is below 65%']}
