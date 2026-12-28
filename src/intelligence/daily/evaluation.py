from datetime import datetime,timezone
from pathlib import Path
import json,sqlite3,hashlib
import numpy as np
import pandas as pd
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.selective.data import root as phase4


def resolve_all(archive):
    from src.intelligence.governance import ResearchLedger
    from src.intelligence.forward_returns import resolve as close_resolve
    from src.intelligence.selective.ledger import resolve
    from src.intelligence.selective.errors import analyse_matured
    result=dict(legacy_barrier=ResearchLedger(archive).resolve(),legacy_close=close_resolve(archive),selective_profit=resolve(archive),legacy_errors=analyse_matured(archive))
    return result


def scorecards(manifest):
    from src.intelligence.selective.validation import probability_metrics
    path=phase4()/'selective_forward.sqlite3';models={};analysed=0
    with sqlite3.connect(path) as c:
        c.row_factory=sqlite3.Row;rows=[dict(r) for r in c.execute('SELECT f.*,o.body AS outcome FROM forecasts f LEFT JOIN outcomes o ON f.id=o.prediction_id')]
    with sqlite3.connect(home()/'workflow.sqlite3') as c:
        c.execute('CREATE TABLE IF NOT EXISTS prediction_errors(prediction_id TEXT PRIMARY KEY,created_at TEXT NOT NULL,prediction_hash TEXT NOT NULL,body TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_prediction_errors_{op} BEFORE {op} ON prediction_errors BEGIN SELECT RAISE(ABORT,'immutable error association'); END")
        for r in rows:
            if not r['outcome']:continue
            body=json.loads(r['body']);outcome=json.loads(r['outcome']);error=bool((body['p_profit']>=.5)!=bool(outcome['profit']))
            analysis=dict(prediction_error=error,charges_flip=outcome.get('gross_return_pct',0)>0 and outcome['net_return_pct']<=0,market_direction=None,sector_weakness=None,stock_specific_weakness=None,false_breakout=None,unexpected_volatility=None,poor_entry_timing=None,corporate_events=None,uncertainty_interval=[body['net_low'],body['net_high']],data_quality='Resolver accepted unchanged origin prefix and complete observed path',note='Unknown causal attribution remains unknown; no model/outcome is changed')
            c.execute('INSERT OR IGNORE INTO prediction_errors VALUES(?,?,?,?)',(r['id'],datetime.now(timezone.utc).isoformat(),r['sha256'],json.dumps(analysis,sort_keys=True)));analysed+=1
    for model_id in sorted({r['model_id'] for r in rows}):
        group=[r for r in rows if r['model_id']==model_id];matured=[r for r in group if r['outcome']];m=dict(predictions=len(group),matured=len(matured),independent_dates=len({r['data_asof'] for r in matured}),qualified=False)
        if matured:
            f=pd.DataFrame(dict(origin_time=[pd.Timestamp(r['data_asof']) for r in matured]));outcomes=[json.loads(r['outcome']) for r in matured];p=[json.loads(r['body'])['p_profit'] for r in matured];y=[o['profit'] for o in outcomes];h=str(group[0]['horizon']);state=Path(manifest['models'][h]['report']['folder'])/'mixture/component_0/state.json';prior=json.loads(state.read_text())['frequency'];m['accuracy']=probability_metrics(p,y,f,prior);m['mean_event_net_return_pct']=float(np.mean([o['net_return_pct'] for o in outcomes]));m['event_charges_inr']=float(sum(o['charges'] for o in outcomes));m['portfolio_return']=None;m['profit_factor']=None;m['profitability_note']='Overlapping model events are not an investable portfolio. Cash PF/returns are available separately from actual paper positions.'
        models[model_id]=m
    from config.settings import DATABASE_PATH
    from src.paper_trading.journal import PaperJournal
    journal=PaperJournal(DATABASE_PATH);closed=[p for p in journal.get_positions() if not p.is_open];wins=sum(p.realized_pnl for p in closed if p.realized_pnl>0);loss=-sum(p.realized_pnl for p in closed if p.realized_pnl<0)
    paper=dict(closed_trades=len(closed),net_pnl_inr=float(sum(p.realized_pnl for p in closed)),charges_inr=float(sum(p.total_costs_paid for p in closed)),win_rate=float(np.mean([p.realized_pnl>0 for p in closed])) if closed else None,profit_factor=float(wins/loss) if loss else None,maximum_drawdown=None,note='Cash P&L of actual paper positions; not live-money results. No paper trade is opened or closed by this workflow.')
    return dict(models=models,paper=paper,error_analyses=analysed,matured_independent_dates=len({r['data_asof'] for r in rows if r['outcome']}),live_orders=False,automatic_promotion=False)


class CachedArchive:
    """Bounded version-keyed I/O cache, including identical historical snapshots."""
    def __init__(self,archive):
        from collections import OrderedDict
        self.archive=archive;self.paths=archive.paths;self.cache=OrderedDict();self.latest=archive.inventory()
    def connect(self):return self.archive.connect()
    def inventory(self,*args,**kwargs):return self.archive.inventory(*args,**kwargs)
    def load(self,instrument,timeframe='1d',known_at=None,verify=True):
        if known_at is None:key=self.latest.get(instrument,{}).get('id')
        else:
            from src.quant.core import instant
            with self.archive.connect() as c:
                row=c.execute('SELECT id FROM versions WHERE instrument=? AND timeframe=? AND observed_at<=? ORDER BY observed_at DESC,id DESC LIMIT 1',(instrument,timeframe,instant(known_at).isoformat())).fetchone();key=row['id'] if row else None
        lookup=(instrument,timeframe,key)
        if lookup not in self.cache:
            self.cache[lookup]=self.archive.load(instrument,timeframe,known_at,verify)
            if len(self.cache)>128:self.cache.popitem(last=False)
        self.cache.move_to_end(lookup);return self.cache[lookup]
