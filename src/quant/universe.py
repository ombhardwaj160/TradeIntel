"""Exchange master discovery and point-in-time snapshots. No synthetic symbols."""
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import csv
import json
import re
import urllib.request
import urllib.error

from src.quant.core import canonical, digest, instant

NSE_MASTER = 'https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv'
NSE_SME_MASTER = 'https://nsearchives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv'
BSE_MASTER = 'https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active'
FNO_MASTER = 'https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv'


def get_public(url, limit=20_000_000):
    from urllib.parse import urlparse
    parsed = urlparse(url)
    allowed = {'nsearchives.nseindia.com','www.nseindia.com','www.nseindia.in','api.bseindia.com'}
    if parsed.scheme != 'https' or parsed.hostname not in allowed:
        raise ValueError('Only allowlisted public exchange HTTPS endpoints are accepted')
    request = urllib.request.Request(url, headers={'User-Agent':'TradeIntel-Research/1.0','Accept':'application/json,text/csv','Referer':'https://www.bseindia.com/' if 'bseindia' in url else 'https://www.nseindia.com/'})
    # Guarded: HTTPS scheme and allowlisted exchange hosts validated above.
    with urllib.request.urlopen(request, timeout=25) as response:  # nosec B310
        if urlparse(response.url).hostname not in allowed: raise ValueError('Unapproved redirect')
        body = response.read(limit+1)
    if len(body)>limit: raise ValueError('Exchange response exceeds size limit')
    return body.decode('utf-8-sig')


def parse_master(text, exchange):
    if len(text)>20_000_000 or exchange not in ('NSE','BSE'): raise ValueError('Invalid master')
    rows = json.loads(text) if text.lstrip().startswith('[') else list(csv.DictReader(StringIO(text)))
    result = {}
    for row in rows:
        row = {str(k).strip().lower().replace(' ','_'):v for k,v in row.items()}
        if exchange=='NSE':
            if str(row.get('series','EQ')).strip() not in ('EQ','BE','BZ','SM','ST','SZ'): continue
            symbol = str(row.get('symbol','')).strip().upper()
            name = row.get('name_of_company',row.get('name',''))
            isin = row.get('isin_number',row.get('isin',''))
        else:
            symbol = str(row.get('scrip_cd',row.get('scrip_code',row.get('scripcode',row.get('security_code',''))))).strip()
            name = row.get('scripname',row.get('security_name',row.get('scrip_name',row.get('name',''))))
            isin = row.get('isin_number',row.get('isin_no',row.get('isin','')))
            if not re.fullmatch(r'\d{6}',symbol): continue
        if not re.fullmatch(r'[A-Z0-9&_.-]{1,40}',symbol) or not name: continue
        listing = str(row.get('date_of_listing',row.get('listing_date',''))).strip()
        lot=row.get('market_lot',row.get('lot_size'))
        try: lot=int(float(lot)) if lot is not None else None
        except (TypeError,ValueError): lot=None
        result[symbol] = dict(symbol=symbol,name=str(name).strip()[:240],exchange=exchange,isin=str(isin).strip(),listing_date=listing,
                              lot_size=lot if lot and lot>0 else None,series=str(row.get('series','')),board=row.get('board','SME' if row.get('series') in ('SM','ST','SZ') else 'Mainboard'),
                              sector=str(row.get('industry',row.get('sector','General'))).strip(),is_fno=False,
                              trading_symbol=str(row.get('scrip_id',row.get('security_id',symbol))).strip())
    if not result: raise ValueError('No valid equity securities found; the previous master was retained')
    return sorted(result.values(),key=lambda x:x['symbol'])


class Universe:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)

    def import_master(self,text,exchange,source,full_snapshot=True):
        rows=parse_master(text,exchange)
        snapshot=dict(exchange=exchange,observed_at=datetime.now(timezone.utc).isoformat(),source=source,
                      full_snapshot=bool(full_snapshot),historical_membership_verified=False,rows=rows)
        path=self.folder/f'{exchange}_{digest(snapshot)[:20]}.json'
        with path.open('x',encoding='utf-8') as f: f.write(canonical(snapshot))
        return snapshot

    def refresh(self,exchange):
        source=NSE_MASTER if exchange=='NSE' else BSE_MASTER
        if exchange=='NSE':
            # The mainboard file alone is not the full NSE stock universe.
            main=parse_master(get_public(NSE_MASTER),'NSE')
            sme=parse_master(get_public(NSE_SME_MASTER),'NSE')
            for row in sme: row['board']='SME'
            rows={r['symbol']:r for r in sme}
            rows.update({r['symbol']:r for r in main})
            return self.import_master(json.dumps(list(rows.values())),exchange,NSE_MASTER+' + '+NSE_SME_MASTER)
        return self.import_master(get_public(source),exchange,source)

    def latest(self,exchange,at=None):
        snapshots=[]
        for p in self.folder.glob(f'{exchange}_*.json'):
            s=json.loads(p.read_text(encoding='utf-8'))
            if s.get('exchange')!=exchange: continue
            if at is None or instant(s['observed_at'])<=instant(at): snapshots.append(s)
        return max(snapshots,key=lambda s:s['observed_at']) if snapshots else None

    def membership(self,exchange,at):
        s=self.latest(exchange,at)
        if not s or not s['full_snapshot']: raise ValueError('No full universe snapshot was known at the backtest date; survivorship safety cannot be established')
        return s['rows']

    def refresh_fno(self):
        text=get_public(FNO_MASTER)
        rows=list(csv.reader(StringIO(text)))
        header=next((i for i,r in enumerate(rows) if any('SYMBOL' in str(v).upper() for v in r)),None)
        if header is None: raise ValueError('No symbol column in NSE F&O lot file')
        index=next(i for i,v in enumerate(rows[header]) if 'SYMBOL' in str(v).upper())
        symbols=sorted({r[index].strip().upper() for r in rows[header+1:] if len(r)>index and re.fullmatch('[A-Z0-9&_.-]{1,40}',r[index].strip().upper())})
        if len(symbols)<50: raise ValueError('Incomplete F&O response; prior eligibility retained')
        snapshot=dict(exchange='NSE_FNO',source=FNO_MASTER,observed_at=datetime.now(timezone.utc).isoformat(),symbols=symbols,
                      note='Underlying eligibility only; exact expiry/strike/lot must come from a current contract master')
        path=self.folder/f'NSE_FNO_{digest(snapshot)[:20]}.json'
        path.write_text(canonical(snapshot),encoding='utf-8')
        return snapshot


def coverage(rows,inventory,asof):
    from datetime import date
    today=date.fromisoformat(str(asof)[:10])
    results=[]
    for r in rows:
        info=inventory.get(f"{r['exchange']}:{r['symbol']}",{})
        last=info.get('latest')
        status='Missing' if not last else ('Stale' if (today-date.fromisoformat(last[:10])).days>4 else 'Recent EOD; not live')
        results.append(dict(r,data_status=status,bars=info.get('bars',0),latest=last))
    return results
