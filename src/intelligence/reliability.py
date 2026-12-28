"""Session-keyed, immutable-source reconciliation; never rebase frozen inputs."""
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

OHLCV = ['open', 'high', 'low', 'close', 'volume']
IST = 'Asia/Kolkata'
POLICY = 'phase6-original-overlap-and-official-path-v1'


def canonical_candles(frame):
    """Indian daily bars are keyed by their local trading date, not UTC midnight."""
    if frame.empty or not {'timestamp', *OHLCV}.issubset(frame):
        raise ValueError('Nonempty timestamped OHLCV required')
    typed = isinstance(frame.timestamp.dtype, pd.DatetimeTZDtype)
    if frame.timestamp.isna().any() or (not typed and any(pd.Timestamp(t).tzinfo is None for t in frame.timestamp)):
        raise ValueError('Naive daily timestamp: exchange timezone must be explicit')
    d = frame[['timestamp'] + OHLCV].copy()
    d['timestamp'] = pd.to_datetime(d.timestamp, utc=True)
    local = d.timestamp.dt.tz_convert(IST).dt.tz_localize(None)
    d['session_id'] = local.to_numpy(dtype='datetime64[D]').astype(str).astype(object)
    if d.session_id.duplicated().any():
        raise ValueError('Duplicate daily trading session')
    if not d.session_id.is_monotonic_increasing:
        raise ValueError('Unsorted daily sessions')
    d[OHLCV] = d[OHLCV].apply(pd.to_numeric, errors='raise').astype(float)
    if not np.isfinite(d[OHLCV]).all().all() or (d[OHLCV[:4]] <= 0).any().any() or (d.volume < 0).any():
        raise ValueError('Nonfinite/nonpositive OHLCV')
    if ((d.high < d[['open', 'close', 'low']].max(axis=1)) | (d.low > d[['open', 'close', 'high']].min(axis=1))).any():
        raise ValueError('OHLC range is inconsistent')
    return d.set_index('session_id', drop=False)


def candle_digest(frame):
    d = canonical_candles(frame)
    payload = d[['session_id'] + OHLCV].to_json(orient='records', double_precision=15)
    return hashlib.sha256(payload.encode()).hexdigest()


def reconcile_prefix(original, updated, origin, input_sessions=200):
    """Every original row must survive. Only strictly older additions are harmless.

    A 200-session window is a diagnostic, not permission to ignore older revisions:
    recursive/expanding features can depend on the entire original prefix.
    """
    end = pd.Timestamp(origin).tz_convert(IST).strftime('%Y-%m-%d')
    try:
        a, b = canonical_candles(original), canonical_candles(updated)
    except ValueError as exc:
        return dict(policy=POLICY, accepted=False, category='invalid_candles', reason=str(exc))
    a, b = a[a.session_id <= end], b[b.session_id <= end]
    if a.empty:
        return dict(policy=POLICY, accepted=False, category='missing_origin', reason='Original prefix empty')
    missing = a.index.difference(b.index).tolist()
    extra = b.index.difference(a.index).tolist()
    older = [s for s in extra if s < a.session_id.iloc[0]]
    inside = [s for s in extra if s >= a.session_id.iloc[0]]
    common = a.index.intersection(b.index)
    left, right = a.loc[common, OHLCV], b.loc[common, OHLCV]
    same = np.isclose(left.to_numpy(), right.to_numpy(), rtol=1e-10, atol=1e-8)
    changed = ~same.all(axis=1)
    changed_sessions = common[changed].tolist()
    changed_columns = {c: int((~same[:, i]).sum()) for i, c in enumerate(OHLCV)}
    window = set(a.tail(input_sessions).index)
    timestamp_changes = int((a.loc[common, 'timestamp'].array.as_unit('ns').asi8 != b.loc[common, 'timestamp'].array.as_unit('ns').asi8).sum())
    suspected_factor = None
    if changed.any():
        ratios = right.loc[changed_sessions, OHLCV[:4]].to_numpy() / left.loc[changed_sessions, OHLCV[:4]].to_numpy()
        factor = float(np.median(ratios))
        if abs(factor - 1) > .01 and np.max(abs(ratios / factor - 1)) < .002:
            suspected_factor = factor
    accepted = not missing and not inside and not changed_sessions
    category = ('older_history_only' if older else 'timestamp_representation_only' if timestamp_changes else 'unchanged') if accepted else ('missing_sessions' if missing else 'inserted_sessions' if inside else 'possible_corporate_action' if suspected_factor else 'changed_ohlcv')
    return dict(policy=POLICY, accepted=accepted, category=category, original_rows=len(a), updated_rows=len(b), added_older_sessions=len(older), added_inside_sessions=inside, missing_sessions=missing, changed_rows=len(changed_sessions), changed_columns=changed_columns, changed_session_examples=changed_sessions[:20], changed_in_input_window=sum(s in window for s in changed_sessions), timestamp_representation_changes=timestamp_changes, suspected_price_factor=suspected_factor, corporate_action_verified=False, original_prefix_digest=candle_digest(a.reset_index(drop=True)), surviving_prefix_digest=candle_digest(b.loc[a.index].reset_index(drop=True)) if not missing else None, note='Suspected corporate actions are never automatically treated as verified. Frozen feature rows are not recomputed.')


def parse_bhavcopy(raw, session):
    d = pd.read_csv(BytesIO(raw)).rename(columns=lambda s: s.strip())
    required = {'SYMBOL', 'SERIES', 'DATE1', 'OPEN_PRICE', 'HIGH_PRICE', 'LOW_PRICE', 'CLOSE_PRICE', 'TTL_TRD_QNTY'}
    if not required.issubset(d):
        raise ValueError('Official NSE OHLCV schema unavailable')
    dates = pd.to_datetime(d.DATE1.astype(str).str.strip(), format='%d-%b-%Y', errors='coerce').dt.strftime('%Y-%m-%d')
    if not dates.eq(str(session)).all():
        raise ValueError('Official report session mismatch')
    d = d[d.SERIES.astype(str).str.strip().eq('EQ')].copy()
    d['symbol'] = d.SYMBOL.astype(str).str.strip()
    if d.symbol.duplicated().any():
        raise ValueError('Duplicate official EQ symbol')
    mapping = dict(OPEN_PRICE='open', HIGH_PRICE='high', LOW_PRICE='low', CLOSE_PRICE='close', TTL_TRD_QNTY='volume', PREV_CLOSE='previous_close', DELIV_QTY='delivery_quantity', DELIV_PER='delivery_pct')
    for source, target in mapping.items():
        if source in d:
            d[target] = pd.to_numeric(d[source].astype(str).str.strip(), errors='coerce')
    if not np.isfinite(d[OHLCV]).all().all():
        raise ValueError('Nonfinite official OHLCV')
    d['session_id'] = str(session)
    return d.set_index('symbol', drop=False)


def official_match(frame, symbol, sessions, official):
    d = canonical_candles(frame)
    errors = []
    evidence = []
    for session in sessions:
        item = official.get(str(session))
        if item is None or symbol not in item['frame'].index or str(session) not in d.index:
            errors.append(dict(session=str(session), reason='Missing independent NSE candle'))
            continue
        a, b = d.loc[str(session)], item['frame'].loc[symbol]
        differences = {c: float(a[c] - b[c]) for c in OHLCV}
        # Half-paise tolerates binary float representation, not a market-price tick.
        bad = [c for c in OHLCV[:4] if abs(differences[c]) > .00500001]
        if abs(differences['volume']) > .5:
            bad.append('volume')
        if bad:
            errors.append(dict(session=str(session), reason='NSE/provider OHLCV disagreement', columns=bad, differences=differences))
        evidence.append(dict(session=str(session), source=item['record']['source'], sha256=item['record']['sha256'], first_observed_at=item['record']['first_observed_at'], price_basis='as_traded', differences=differences))
    return dict(accepted=not errors, errors=errors, independent_evidence=evidence, checked_sessions=len(sessions))


def official_sources(runtime, sessions, allow_download=False):
    """Reuse checksummed official raw files; bounded public fetching only if absent."""
    root = Path(runtime)
    result, errors = {}, {}
    path = root / 'phase4/intake/snapshots.sqlite3'
    records = []
    if path.exists():
        with sqlite3.connect('file:' + path.as_posix() + '?mode=ro', uri=True) as c:
            c.execute('PRAGMA query_only=ON')
            records = [json.loads(r[0]) for r in c.execute('SELECT body FROM snapshots')]
    for session in sessions:
        key = str(session)
        matches = [r for r in records if r.get('report_date') == key and 'sec_bhavdata_full_' in r.get('source', '')]
        try:
            if matches:
                record = sorted(matches, key=lambda r: r['first_observed_at'])[0]
                raw = Path(record['path']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != record['sha256']:
                    raise ValueError('Official snapshot checksum mismatch')
            elif allow_download:
                from src.intelligence.selective.intake import fetch, save_snapshot
                day = date.fromisoformat(key)
                url = f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv'
                raw = fetch(url)
                parsed = parse_bhavcopy(raw, key)
                record = save_snapshot('phase6_bhavcopy', url, raw, key, len(parsed))
            else:
                raise ValueError('No archived official OHLCV report')
            result[key] = dict(record=record, frame=parse_bhavcopy(raw, key))
        except Exception as exc:
            errors[key] = str(exc)
    return result, errors


def incremental_merge(old, new, session):
    """Preserve old rows; do not silently overwrite revised overlapping candles."""
    b = canonical_candles(new)
    b = b[b.session_id <= str(session)]
    if b.empty:
        raise ValueError('No completed source session')
    if old.empty:
        return b[['timestamp'] + OHLCV].reset_index(drop=True), dict(category='initial', accepted=True)
    a = canonical_candles(old)
    overlap = b[b.session_id <= a.session_id.iloc[-1]]
    # A short incremental response need not repeat the full original prefix.
    common = a.index.intersection(overlap.index)
    if len(common) and not np.isclose(a.loc[common, OHLCV], overlap.loc[common, OHLCV], rtol=1e-10, atol=1e-8).all():
        raise ValueError('Overlapping OHLCV revised: quarantined; cached snapshot preserved')
    inside = overlap.index.difference(a.index)
    if len(inside):
        raise ValueError('Incremental provider inserted historical sessions; reconciliation required')
    added = b[b.session_id > a.session_id.iloc[-1]]
    merged = pd.concat([a[['timestamp'] + OHLCV], added[['timestamp'] + OHLCV]], ignore_index=True)
    canonical_candles(merged)
    return merged, dict(category='incremental', accepted=True, appended=len(added), original_rows_preserved=len(a))


def require_market_context(frame):
    names = ['market_ret1', 'market_ret5', 'market_ret20', 'market_vol20']
    missing = [n for n in names if n not in frame or not np.isfinite(pd.to_numeric(frame[n], errors='coerce')).all()]
    if missing:
        raise ValueError('Missing current market context: ' + ','.join(missing))


def frozen_input_proof(original, updated, origin, symbol, market_times, official, price_basis_old, price_basis_new, horizon=1):
    reconciliation = reconcile_prefix(original, updated, origin)
    if not reconciliation['accepted']:
        return dict(accepted=False, reconciliation=reconciliation, reason='Original input prefix changed')
    if price_basis_old != price_basis_new or price_basis_old == 'unknown':
        return dict(accepted=False, reconciliation=reconciliation, reason='Unverified price-basis conversion')
    day = pd.Timestamp(origin).tz_convert(IST).strftime('%Y-%m-%d')
    times = pd.DatetimeIndex(market_times).tz_convert(IST)
    future = times[times > pd.Timestamp(origin).tz_convert(IST)]
    if len(future)<horizon:
        return dict(accepted=False, reconciliation=reconciliation, reason='Outcome session absent')
    sessions = [day]+[t.strftime('%Y-%m-%d') for t in future[:horizon]]
    independent = official_match(updated, symbol, sessions, official)
    if not independent['accepted']:
        return dict(accepted=False,reconciliation=reconciliation,official=independent,reason='Independent NSE verification unavailable or failed')
    boundaries=[]
    for previous,current in zip(sessions[:-1],sessions[1:]):
        before=official[previous]['frame'].loc[symbol];after=official[current]['frame'].loc[symbol]
        prior=float(after.get('previous_close',np.nan));close=float(before.close)
        ok=bool(np.isfinite(prior) and abs(prior-close)<=.00500001)
        boundaries.append(dict(previous_session=previous,session=current,original_close=close,official_previous_close=prior if np.isfinite(prior) else None,continuous=ok))
    continuous=all(b['continuous'] for b in boundaries)
    return dict(accepted=continuous,reconciliation=reconciliation,official=independent,price_basis_boundaries=boundaries,reason=None if continuous else 'Corporate-action or price-basis discontinuity requires independent adjustment review')


def quality_scorecard(frame, market_sessions=None, expected_session=None):
    try:
        d=canonical_candles(frame)
    except ValueError as exc:return dict(score=0,status='INVALID',reason=str(exc),eligible=False)
    missing=[]
    if market_sessions is not None:
        expected=[str(s) for s in market_sessions if d.session_id.iloc[0]<=str(s)<=d.session_id.iloc[-1]]
        missing=sorted(set(expected)-set(d.index))
    stale=expected_session is not None and d.session_id.iloc[-1]!=str(expected_session)
    score=max(0,100-30*stale-min(50,5*len(missing)))
    return dict(score=score,status='STALE' if stale else 'MISSING_SESSIONS' if missing else 'VALID',rows=len(d),first_session=d.session_id.iloc[0],last_session=d.session_id.iloc[-1],missing_sessions=missing,eligible=not stale and not missing,interpretation='Transparent data completeness score, not a prediction probability.')


def append_official_session(old,symbol,session,official,calendar):
    """Append an independently verified raw bar without rewriting cached history."""
    a=canonical_candles(old);prior=a.session_id.iloc[-1]
    if str(calendar.following(date.fromisoformat(prior),1))!=str(session):raise ValueError('Official append would skip a verified trading session')
    proof=official_match(old,symbol,[prior],official)
    if not proof['accepted'] and any(e.get('columns')!=['volume'] for e in proof['errors']):raise ValueError('Previous cached prices do not match independent NSE prices')
    item=official.get(str(session))
    if item is None or symbol not in item['frame'].index:raise ValueError('Current official NSE candle unavailable')
    row=item['frame'].loc[symbol]
    if not np.isfinite(row.get('previous_close',np.nan)) or abs(float(row.previous_close)-float(a.iloc[-1].close))>.00500001:
        raise ValueError('Corporate action or price-basis discontinuity at official append boundary')
    if abs(float(row.open)/float(a.iloc[-1].close)-1)>.4:raise ValueError('Large opening discontinuity needs independently verified corporate-action review')
    new=pd.DataFrame([dict(timestamp=pd.Timestamp(str(session),tz=IST).tz_convert('UTC'),**{c:float(row[c]) for c in OHLCV})])
    merged,detail=incremental_merge(old,new,session)
    detail.update(official_current_sha256=item['record']['sha256'],official_previous_sha256=official[prior]['record']['sha256'],previous_prices_verified=True,previous_full_ohlcv_verified=proof['accepted'],historical_volume_discrepancies=proof['errors'],original_input_rows_preserved=True,history_adjusted=False)
    return merged,detail


def reconcile_official_volumes(frame,symbol,official,through):
    """Correct only exchange volume where all four prices already match.

    The caller must create a NEW immutable version. No price, timestamp or share
    adjustment is inferred. Discrepancies in any price remain quarantined.
    """
    a=canonical_candles(frame);result=a[['timestamp']+OHLCV].copy();changes=[];quarantined=[]
    first=(pd.Timestamp(str(through))-pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    for session,item in official.items():
        if not first<=session<=str(through) or session not in a.index or symbol not in item['frame'].index:continue
        old=a.loc[session];raw=item['frame'].loc[symbol]
        price_bad=[c for c in OHLCV[:4] if abs(float(old[c])-float(raw[c]))>.00500001]
        if price_bad:quarantined.append(dict(session=session,reason='Unverified price-basis or price revision',columns=price_bad));continue
        if abs(float(old.volume)-float(raw.volume))>.5:
            result.loc[session,'volume']=float(raw.volume);changes.append(dict(session=session,original_volume=float(old.volume),official_volume=float(raw.volume),source_sha256=item['record']['sha256'],source=item['record']['source']))
    return result.reset_index(drop=True),dict(volume_changes=changes,quarantined=quarantined,all_prices_unchanged=True,all_timestamps_unchanged=True,no_adjustment_factor_applied=True)


def official_index_source(runtime,session,allow_download=False):
    root=Path(runtime);day=date.fromisoformat(str(session));url=f'https://nsearchives.nseindia.com/content/indices/ind_close_all_{day:%d%m%Y}.csv'
    records=[];db=root/'phase4/intake/snapshots.sqlite3'
    if db.exists():
        with sqlite3.connect('file:'+db.as_posix()+'?mode=ro',uri=True) as c:
            records=[json.loads(r[0]) for r in c.execute('SELECT body FROM snapshots')]
    matches=[r for r in records if r.get('source')==url]
    if matches:
        record=sorted(matches,key=lambda x:x['first_observed_at'])[0];raw=Path(record['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Official index checksum changed')
    elif allow_download:
        from src.intelligence.selective.intake import fetch,save_snapshot
        raw=fetch(url);record=save_snapshot('phase6_official_index',url,raw,str(session),0)
    else:raise ValueError('Independent official index report unavailable')
    d=pd.read_csv(BytesIO(raw)).rename(columns=lambda x:x.strip().lower())
    row=d[d['index name'].astype(str).str.strip().str.upper().eq('NIFTY 50')]
    if len(row)!=1:raise ValueError('Unique official NIFTY50 observation required')
    row=row.iloc[0];actual=pd.to_datetime(row['index date'],dayfirst=True).date()
    if actual!=day:raise ValueError('Official index session mismatch')
    value=float(str(row['closing index value']).replace(',',''))
    if not np.isfinite(value) or value<=0:raise ValueError('Invalid official index close')
    return dict(close=value,record=record)
