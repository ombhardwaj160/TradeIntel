from pathlib import Path
import sys,json,sqlite3,hashlib,tempfile,shutil,os
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.daily.setup import configure,verify_frozen
from src.quant.control import runtime


def fingerprint(path,table):
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as c:rows=c.execute('SELECT * FROM "'+table+'"').fetchall()
    return dict(rows=len(rows),sha256=hashlib.sha256(json.dumps(sorted(rows,key=str),default=str,sort_keys=True).encode()).hexdigest())


manifest=configure();verify_frozen(manifest);checks={}
for database,tables,current in [('research.sqlite3',['research_predictions','research_outcomes'],runtime()/'intelligence/research.sqlite3'),('selective_forward.sqlite3',['forecasts','outcomes'],runtime()/'phase4/selective_forward.sqlite3')]:
    for table in tables:
        before=fingerprint(home()/'backups'/database,table);after=fingerprint(current,table);assert before==after,(table,before,after);checks[table]=after
frozen=json.loads((PROJECT/'experiments/phase12f/EXP_D_FROZEN_MANIFEST.json').read_text());expd={r['path']:hashlib.sha256((PROJECT/r['path']).read_bytes()).hexdigest()==r['sha256'] for r in frozen['source_file_hashes'].values()};assert all(expd.values())
source=Path(manifest['universe_source']['path'])
with source.open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==manifest['universe_source']['sha256']
old=json.loads((runtime()/'phase4/reports/INITIAL_AUDIT.json').read_text());paper={table:fingerprint(PROJECT/'trading_journal.sqlite3',table) for table in old['paper']};assert paper==old['paper']
result=dict(frozen_models_unchanged=True,frozen_model_count=6,original_prediction_records=checks,frozen_expd=expd,original_feature_panel_unchanged=True,paper_unchanged=True,paper=paper,real_money_orders=False)
atomic_json(home()/'setup/preservation_verified.json',result)

# Render the original application's Research screen with an isolated account.
import config.settings as settings
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash
os.environ['TRADEINTEL_MARKET_DATA']=str(runtime()/'intelligence/dashboard_data')
with tempfile.TemporaryDirectory(dir=home()/'tmp',ignore_cleanup_errors=True) as tmp:
    destination=Path(tmp);settings.DATA_DIR=destination;settings.DATABASE_PATH=destination/'journal.sqlite3';settings.MANIFESTS_DIR=destination/'manifests';shutil.copytree(PROJECT/'data/manifests',settings.MANIFESTS_DIR)
    with sqlite3.connect((PROJECT/'trading_journal.sqlite3').as_uri()+'?mode=ro',uri=True) as a,sqlite3.connect(settings.DATABASE_PATH) as b:a.backup(b)
    app=AppTest.from_file(PROJECT/'dashboard.py',default_timeout=100);app._page_hash=calc_hash('intelligence');app.run();assert not app.exception,[e.message for e in app.exception]
    next(v for v in app.segmented_control if v.label=='Workspace').set_value('Research').run();assert not app.exception,[e.message for e in app.exception]
    assert any(r.label=='Download daily performance report' for r in app.get('download_button'))
    atomic_json(home()/'setup/ui_verified.json',dict(original_app=True,daily_research_status_visible=True,daily_report_download_available=True,original_journal_used_for_test=False))
print(json.dumps(dict(preservation=True,original_app_daily_report=True,legacy_forecasts=checks['research_predictions']['rows'],selective_forecasts=checks['forecasts']['rows'])),flush=True)
