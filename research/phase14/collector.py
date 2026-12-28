"""Research-only immutable intake for a source response observed by the caller."""
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


ALLOWED={'www.nseindia.in','nsearchives.nseindia.in','nsearchives.nseindia.com',
         'alfred.stlouisfed.org','www.bseindia.com','www.fbil.org.in'}
KINDS={'announcement','financial_result','corporate_action','security_master','delivery','market_context','correction'}


def immutable_write(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
    other=Path(temp.name)
    try:
        try:
            os.link(other,path)
        except FileExistsError:
            return False
        return True
    finally:
        other.unlink()


def record_response(root,*,kind,source,provider_id,body,published=None,supersedes=None,clock=None):
    """Archive already received bytes. No network, scheduling, or ledger access."""
    if kind not in KINDS or not isinstance(body,bytes) or not 0<len(body)<=2_500_000:
        raise ValueError('Kind or payload size outside the research contract')
    endpoint=urlsplit(source)
    if endpoint.scheme!='https' or endpoint.hostname not in ALLOWED or endpoint.username or endpoint.password:
        raise ValueError('Unapproved public source')
    if not provider_id or len(provider_id)>200:
        raise ValueError('Invalid provider record ID')
    observed=(clock or (lambda:datetime.now(timezone.utc)))()
    if observed.tzinfo is None or published is not None and (published.tzinfo is None or published>observed):
        raise ValueError('Invalid source or actual observation timing')
    if kind=='correction':
        if not supersedes or len(supersedes)!=64 or any(c not in '0123456789abcdef' for c in supersedes):
            raise ValueError('A correction must link a pinned predecessor')
        previous=json.loads((root/'receipts'/f'{supersedes}.json').read_bytes())
        if previous['source']!=source or previous['provider_id']!=provider_id or datetime.fromisoformat(previous['observed_utc'])>observed:
            raise ValueError('Correction and predecessor do not match')
    digest=sha256(body).hexdigest()
    ident=sha256(json.dumps([kind,source,provider_id,digest,supersedes]).encode()).hexdigest()
    record=dict(id=ident,kind=kind,source=source,provider_id=provider_id,content_sha256=digest,
                published_utc=published.astimezone(timezone.utc).isoformat() if published else None,
                observed_utc=observed.astimezone(timezone.utc).isoformat(),supersedes=supersedes,bytes=len(body))
    payload=root/'body'/f'{digest}.bin'
    immutable_write(payload,body)
    if sha256(payload.read_bytes()).hexdigest()!=digest:
        raise ValueError('Immutable payload mismatch')
    receipt=root/'receipts'/f'{ident}.json'
    immutable_write(receipt,json.dumps(record,indent=2).encode())
    saved=json.loads(receipt.read_bytes())
    if any(saved[k]!=record[k] for k in ('id','source','provider_id','kind','content_sha256','supersedes')):
        raise ValueError('Immutable receipt mismatch')
    return saved


def before_cutoff(record,cutoff):
    if cutoff.tzinfo is None or not record.get('published_utc'):
        return False
    try:
        published=datetime.fromisoformat(record['published_utc'])
        observed=datetime.fromisoformat(record['observed_utc'])
    except (KeyError,TypeError,ValueError):
        return False
    return published.tzinfo is not None and observed.tzinfo is not None and published<=observed<cutoff
