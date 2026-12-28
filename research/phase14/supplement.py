"""Bounded official quarterly-filing and dated-vintage probes."""
from datetime import date, datetime, timedelta, timezone
import os
import sys
import time
from urllib.parse import urlencode, urlsplit

from acquire import APP, HERE, ROOT, WORK, digest, put, read
from collector import record_response


def setup():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_MAX_THREADS'):
        os.environ[key] = '2'
    sys.path[:0] = [str(APP), str(WORK/'phase13')]
    from src.intelligence.research_job_guard import ResearchJob
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    return ResearchJob(4*2**30)


def documents(rows, isin, periods, last):
    from event_study import exchange_time
    for period in periods:
        stamp = [(exchange_time(r.get('exchdisstime')), r) for r in rows if
                 r.get('toDate') == period and r.get('consolidated') == 'Consolidated'
                 and r.get('cumulative') == 'Non-cumulative']
        eligible = [(time, r) for time, r in stamp if time and time.date().isoformat() <= last]
        if not eligible:
            yield period, None, 'no_consolidated_quarter_clock'
            continue
        clock, first = min(eligible, key=lambda pair: pair[0])
        if sum(t == clock for t, _ in eligible) != 1:
            yield period, None, 'ambiguous_first_filing'
            continue
        link = urlsplit(first.get('xbrl') or '')
        if first.get('isin') != isin:
            reason = 'dated_isin_mismatch'
        elif str(first.get('reInd', '')).strip().lower() not in ('n', 'no', 'false', '0'):
            reason = 'revision_or_original_unverified'
        elif not (link.scheme == 'https' and link.hostname in
                  ('nsearchives.nseindia.in', 'nsearchives.nseindia.com') and
                  link.path.startswith('/corporate/xbrl/')):
            reason = 'no_approved_xbrl_attachment'
        else:
            yield period, first, 'eligible_original_metadata'
            continue
        yield period, None, reason


def main():
    job = setup()
    import requests
    from event_study import exchange_time
    from fundamentals import validate_xbrl

    spec = read(HERE/'SUPPLEMENT_DESIGN.json')
    acquisition = read(HERE/'ACQUISITION.json')
    started = datetime.fromisoformat(acquisition['started_utc'])
    output = HERE/'SUPPLEMENT_RECEIPT.json'
    pin = digest(HERE/'SUPPLEMENT_DESIGN.json')
    state = read(output) if output.exists() else dict(design_sha256=pin, sources={}, filings={}, complete=False)
    if state['design_sha256'] != pin:
        raise ValueError('Supplement design changed')
    counts = {}

    def fetch(label, url, kind, published=None):
        requests_so_far = state['sources']
        if label in requests_so_far:
            entry = requests_so_far[label]
            if entry['status'] == 'archived':
                body = (ROOT/'collector'/'body'/f"{entry['content_sha256']}.bin").read_bytes()
                from hashlib import sha256
                if sha256(body).hexdigest() != entry['content_sha256']:
                    raise ValueError('Supplement archive hash mismatch')
                return body
            return None
        host = urlsplit(url).hostname
        entry = dict(source=url, status='not_requested')
        requests_so_far[label] = entry
        denied = any(urlsplit(v['source']).hostname == host and
                     v.get('http') in (301,302,303,307,308,401,403,429) for v in requests_so_far.values())
        if (denied or counts.get(host, 0) >= 4 or len(requests_so_far) > 48 or
                (datetime.now(timezone.utc) - started).total_seconds() >= 3510):
            entry['reason'] = 'host_stop_or_resource_limit'
            return None
        tick = time.monotonic()
        try:
            with requests.get(url, stream=True, allow_redirects=False, timeout=(6, 10),
                              headers={'User-Agent':'TradeIntel-Research/1.0'}) as response:
                entry['http'] = response.status_code
                if response.status_code != 200:
                    raise ValueError(f'HTTP {response.status_code}')
                buffer = bytearray()
                for part in response.iter_content(16384):
                    buffer.extend(part)
                    if len(buffer)>2_500_000 or time.monotonic()-tick>25:
                        raise ValueError('Response exceeded size or elapsed limit')
            body = bytes(buffer)
            entry.update(record_response(ROOT/'collector', kind=kind, source=url, provider_id=label,
                                         body=body, published=published), status='archived')
            counts[host] = 0
            return body
        except (ValueError, OSError, requests.RequestException) as exc:
            counts[host] = counts.get(host, 0) + 1
            entry.update(status='unavailable',reason=str(exc)[:140])
            return None
        finally:
            put(output,state)
            time.sleep(max(0,2-(time.monotonic()-tick)))

    chosen = {}
    for row in acquisition['items'].values():
        if row['admitted'] and row['admitted'] == row['records']:
            chosen.setdefault(row['quintile'],row)
    for row in chosen.values():
        symbol, isin = row['symbol'], row['isin']
        url = 'https://www.nseindia.in/api/corporates-financial-results?' + urlencode(
            dict(index='equities', symbol=symbol, period='Quarterly', from_date='01-04-2020', to_date='30-07-2021'))
        blob = fetch(symbol+'_results', url, 'financial_result')
        if not blob:
            continue
        import json
        try:
            rows = json.loads(blob)
            if isinstance(rows,dict):
                rows = rows.get('data')
            if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):
                raise ValueError('Unexpected financial metadata structure')
        except ValueError as exc:
            state['sources'][symbol+'_results']['schema_error'] = str(exc)[:140]
            continue
        for period, raw, status in documents(rows, isin, spec['filings']['period_ends'], '2021-07-30'):
            key = symbol+'_'+period
            entry = dict(symbol=symbol, isin=isin, period_end=period, status=status,
                         metadata_sha256=state['sources'][symbol+'_results']['content_sha256'])
            state['filings'][key] = entry
            if raw is None:
                continue
            stamp = exchange_time(raw['exchdisstime'])
            entry.update(period_start=raw['fromDate'],published_ist=stamp.isoformat(),
                         metadata_provider_id=raw.get('seqNumber'),source=raw['xbrl'])
            xml = fetch(key, raw['xbrl'], 'financial_result', stamp)
            if xml is None:
                entry['status'] = 'attachment_unavailable'
                continue
            from xml.etree.ElementTree import ParseError
            try:
                facts, orphan = validate_xbrl(xml, entry)
                entry.update(status='parsed',facts=facts,orphan_facts=orphan,
                             attachment_sha256=state['sources'][key]['content_sha256'])
            except (ValueError, ParseError) as exc:
                entry.update(status='invalid_xbrl', reason=str(exc)[:100])
        put(output,state)

    sessions = set(read(WORK/'phase11'/'NSE_ARCHIVE_SLATE_2021.json')['regular'])
    first = date(2021, 4, 22)
    for offset in range(0,99,7):
        anchor = first+timedelta(days=offset)
        if str(anchor) not in sessions:
            continue
        vintage = anchor-timedelta(days=2)
        for series in spec['global']['series']:
            params = urlencode(dict(id=series, cosd=vintage-timedelta(days=14), coed=vintage, vintage_date=vintage))
            fetch(f'{series}_{anchor}','https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+params,'market_context')
    state.update(complete=True,job=job.status(),finished_utc=datetime.now(timezone.utc).isoformat())
    put(output,state)
    from collections import Counter
    print(dict(sources=Counter(r['status'] for r in state['sources'].values()),
               filings=Counter(r['status'] for r in state['filings'].values()),job=state['job']), flush=True)


if __name__ == '__main__':
    main()
