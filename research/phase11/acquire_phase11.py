"""Append a dated NSE tranche in the isolated research directory."""
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import os
HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
SUNDAY = HERE.parent / 'sunday_20261206'
ROOT = Path(os.environ.get('TRADEINTEL_RUNTIME', str(APP / 'runtime'))) / 'phase10/lab_a/phase11'
CIRCULARS = ['CMTR54757', 'CMTR57285', 'CMTR59124', 'CMTR59722', 'CMTR60338', 'MSD60340']
HOLIDAYS = set(('2023-01-26 2023-03-07 2023-03-30 2023-04-04 2023-04-07 2023-04-14 '
                '2023-05-01 2023-06-29 2023-08-15 2023-09-19 2023-10-02 2023-10-24 '
                '2023-11-14 2023-11-27 2023-12-25 2024-01-22 2024-01-26').split())
SPECIAL = '2023-11-12'


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year',type=int,choices=[2020,2021,2023],default=2023)
    parser.add_argument('--maximum-regular',type=int)
    args=parser.parse_args()
    sys.path[:0] = [str(APP), str(SUNDAY)]
    from src.intelligence.research_job_guard import ResearchJob
    job = ResearchJob(4 * 2**30)
    import pandas as pd
    import acquire as archive

    began = time.monotonic()
    if args.year==2020:
        start,end='2020-01-01','2020-12-31'
        holidays=set(('2020-02-21 2020-03-10 2020-04-02 2020-04-06 2020-04-10 2020-04-14 '
                      '2020-05-01 2020-05-25 2020-10-02 2020-11-16 2020-11-30 2020-12-25').split())
        specials=['2020-11-14']
        full=['2020-02-01']
        sources=['CMTR42877','CMTR43290']
    elif args.year==2021:
        start,end='2021-01-01','2021-12-31'
        holidays=set(('2021-01-26 2021-03-11 2021-03-29 2021-04-02 2021-04-14 2021-04-21 '
                      '2021-05-13 2021-07-21 2021-08-19 2021-09-10 2021-10-15 2021-11-04 '
                      '2021-11-05 2021-11-19 2021-02-24').split())
        # The exchange confirms a halt followed by an extended 17:00 close.
        specials=['2021-02-24','2021-11-04']
        full=[]
        sources=['CMTR46623','CMPT50078']
    else:
        start,end='2023-01-23','2024-02-29'
        holidays,specials,full,sources=HOLIDAYS,[SPECIAL],['2024-01-20'],CIRCULARS
    suffix='' if args.year==2023 else f'_{args.year}'
    root=ROOT if args.year==2023 else ROOT/f'tranche_{args.year}'
    regular = sorted([d.date().isoformat() for d in pd.date_range(start,end,freq='B')
                      if d.date().isoformat() not in holidays] + full)
    if args.maximum_regular is not None:
        if not 1<=args.maximum_regular<=len(regular):
            parser.error('Archive limit must fit the exact calendar tranche')
        regular=regular[-args.maximum_regular:]
        specials=[date for date in specials if regular[0]<date<regular[-1]]
    keys = dict(regular=regular,special_only=specials,sources=[
        f'https://nsearchives.nseindia.com/content/circulars/{name}.pdf' for name in sources])
    if args.year==2021:
        keys['sources'].append('https://nsearchives.nseindia.com/s3fs-public/inline-files/NSE%20Annual%20Report%202021_0.pdf')
    slate = HERE / f'NSE_ARCHIVE_SLATE{suffix}.json'
    if slate.exists() and json.loads(slate.read_text(encoding='utf-8')) != keys:
        raise ValueError('Registered source slate changed')
    if not slate.exists():
        archive.write_json(slate, keys)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    caches = [raw, archive.ROOT/'raw', archive.ORIGINAL/'raw', archive.pilot.SAMPLES]
    archive.pilot.SAMPLES = raw
    records, frames = [], []
    blocked = False
    failures = 0
    for slot, session in enumerate(sorted(regular + specials), 1):
        day = date.fromisoformat(session)
        rec = dict(session=session, source=archive.pilot.equity_url(day), regular=session not in specials)
        cached = next((entry for folder in caches if (entry := archive.cached_file(day, folder))), None)
        rec['status'] = 'cache' if cached else 'skipped'
        if cached is None and not blocked:
            start = time.monotonic()
            _, result, _ = archive.pilot.fetch(session, rec['source'], 'equity', day)
            time.sleep(max(0, 2 - (time.monotonic() - start)))
            cached = archive.cached_file(day, raw)
            rec.update(status='downloaded' if cached else 'unavailable', http=result.get('http'),
                       last_modified=result.get('last_modified'),error=result.get('error'))
            if not cached:
                failures += 1
                blocked = rec['http'] in (401, 403, 429) or failures >= 4
        if cached:
            data, pin = cached
            rows, quality = archive.adjacent_history(data, day)
            rec.update(sha256=sha256(data).hexdigest(), bytes=len(data), quality=quality,
                       first_observed_at=pin['first_observed_at'], original_publication_at=None)
            frames.append(pd.DataFrame(rows).assign(archive_sha256=rec['sha256']))
        records.append(rec)
        if slot % 25 == 0 or rec['status'] == 'unavailable':
            print(f'{slot}: {session}, {len(frames)} verified, {failures} failed', flush=True)

    if not frames:
        raise ValueError('No new exchange records available')
    result = pd.concat(frames,ignore_index=True).assign(
        exchange='NSE', series='EQ', price_basis='as_traded', original_vintage_verified=False)
    if result.duplicated(['day','exchange','symbol']).any():
        raise ValueError('Duplicate symbol within dated exchange file')
    partial = root/'extension.partial.parquet'
    result.to_parquet(partial,index=False,compression='zstd')
    digest = sha256(partial.read_bytes()).hexdigest()
    dest = root/f'extension_{digest[:16]}.parquet'
    partial.replace(dest)
    inventory = dict(expected_regular=len(regular), available_regular=int(result.loc[~result.day.isin(specials),'day'].nunique()),
                     rows=len(result), isins=int(result['isin'].nunique()), strict_point_in_time_rows=0,
                     path=str(dest), sha256=digest, parquet_bytes=dest.stat().st_size,
                     raw_bytes=sum(r.get('bytes',0) for r in records), records=records, source_halt=blocked,
                     runtime_seconds=round(time.monotonic()-began,2), job=job.status(),
                     collected_at=datetime.now(timezone.utc).isoformat())
    archive.write_json(HERE/f'PHASE11_ARCHIVE_RECEIPT{suffix}.json',inventory)
    print(json.dumps({k:v for k,v in inventory.items() if k!='records'}),flush=True)


if __name__ == '__main__':
    main()
