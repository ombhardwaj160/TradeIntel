"""Look up a saved Phase 8 report or a single frozen scenario. Read-only."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.quant.control import runtime
from src.intelligence.p7_learning import instant
from src.intelligence.p8_memory import Memory,sha
from src.intelligence.p8_research import critique,setups


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--symbol',help='Exchange-qualified ticker, e.g. NSE:RELIANCE')
    parser.add_argument('--origin',help='Recorded origin date as YYYY-MM-DD')
    parser.add_argument('--same-stock',action='store_true')
    parser.add_argument('--as-of',help='Historical, timezone-aware lookup cutoff')
    args=parser.parse_args()
    root=runtime()/'phase8'
    now=datetime.now(timezone.utc)
    if args.symbol:
        if not args.origin:parser.error('--origin is required with --symbol')
        cutoff=instant(args.as_of) if args.as_of else now
        if cutoff>now:parser.error('Lookups cannot request future information')
        db=Memory(root/'scenarios.sqlite3')
        match=db.get(args.symbol.upper(),args.origin,cutoff)
        if match is None:print('No genuinely recorded scenario available by the requested cutoff');return 1
        comparable=db.similar(match,cutoff,same_stock=args.same_stock)
        result=dict(scenario=match,similar=comparable,critic=critique(match,cutoff,comparables=comparable,
                                                                    setup_evidence=setups(match['features'])))
    else:
        if args.origin or args.as_of:parser.error('A frozen scenario symbol is required for a historical lookup')
        pointer=json.loads((root/'latest.json').read_text(encoding='utf-8'))
        target=(root/pointer['report']).resolve()
        if not target.is_relative_to(root/'reports') or sha(target)!=pointer['sha256']:
            raise ValueError('Phase 8 report pointer failed verification')
        report=json.loads(target.read_text(encoding='utf-8'))
        result=dict(session=report['session'],status=report['status'],memory=report['memory'],eligibility=report['eligibility'],
                    independent_market_dates=report['independent_market_dates'],file=str(target))
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
