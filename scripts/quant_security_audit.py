"""Audit the isolated environment against OSV's public batch API, bounded time."""
import importlib.metadata as md
import json
from pathlib import Path
import urllib.request
import sys
from datetime import datetime,timezone
plan=Path(sys.argv[1]) if len(sys.argv)>1 else None
packages=([dict(package=dict(name=d['metadata']['name'],ecosystem='PyPI'),version=d['metadata']['version'].split('+')[0]) for d in json.loads(plan.read_text(encoding='utf-8'))['install']]
          if plan else [dict(package=dict(name=d.metadata['Name'],ecosystem='PyPI'),version=d.version.split('+')[0]) for d in md.distributions()])
request=urllib.request.Request('https://api.osv.dev/v1/querybatch',data=json.dumps(dict(queries=packages)).encode(),headers={'Content-Type':'application/json'},method='POST')
target=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parents[1]/'reports'/('QUANT_SECURITY_'+Path(sys.prefix).name+'.json')
target.parent.mkdir(parents=True,exist_ok=True)
result=dict(audited_at=datetime.now(timezone.utc).isoformat(),source='https://api.osv.dev/v1/querybatch',packages=len(packages),scope='Known published vulnerabilities; not a guarantee of safety')
try:
    # Guarded: static https://api.osv.dev endpoint
    with urllib.request.urlopen(request,timeout=30) as response: raw=json.load(response)  # nosec B310
    findings=[dict(package=p['package']['name'],version=p['version'],vulnerabilities=r.get('vulns',[])) for p,r in zip(packages,raw['results']) if r.get('vulns')]
    result.update(status='completed',findings=findings)
except Exception as exc: result.update(status='unavailable',reason=str(exc))
target.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
