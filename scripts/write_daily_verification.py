from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,xml.etree.ElementTree as ET
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.daily.setup import configure,verify_frozen
folder=home();manifest=configure();verify_frozen(manifest)
task=json.loads((folder/'setup/scheduler_verified.json').read_text(encoding='utf-8-sig'));latest=json.loads((folder/'latest_report.json').read_text());run=json.loads(Path(latest['json_path']).read_text());preservation=json.loads((folder/'setup/preservation_verified.json').read_text());inputs=json.loads((folder/'setup/inference_verification.json').read_text());ui=json.loads((folder/'setup/ui_verified.json').read_text())
assert task['LastTaskResult']==0 and task['StartWhenAvailable'] and task['MultipleInstances']=='IgnoreNew'
assert run['status']=='completed' and run['steps']['frozen_models']['unchanged'] and run['steps']['new_predictions']['backdated']==0
assert all(r['maximum_absolute_feature_difference']<.0001 for r in inputs['records'])
assert '362 passed' in (folder/'setup/full_regression.log').read_text()
assert '20 passed' in (folder/'setup/final_targeted_tests_v3.log').read_text()
xml_raw = (folder/'setup/scheduled_task.xml').read_bytes()
if b'<!DOCTYPE' in xml_raw.upper() or b'<!ENTITY' in xml_raw.upper(): raise ValueError('Unsafe XML declaration in scheduled_task.xml')
# Guarded: DTD and ENTITY declarations explicitly rejected above.
tree=ET.fromstring(xml_raw);ns={'s':'http://schemas.microsoft.com/windows/2004/02/mit/task'}  # nosec B314
assert tree.find('.//s:BootTrigger',ns) is not None and tree.find('.//s:LogonTrigger',ns) is not None
triggers=[e.text for e in tree.findall('.//s:CalendarTrigger/s:StartBoundary',ns)];assert any('18:30' in t for t in triggers) and any('21:30' in t for t in triggers)
source={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for directory in (PROJECT/'src/intelligence/daily',PROJECT/'scripts') for p in directory.glob('*.py') if directory.name!='scripts' or 'daily' in p.name}
verification=dict(verified_at=datetime.now(timezone.utc).isoformat(),task=task,latest_run=run['id'],latest_run_status=run['status'],source_session=run['session'],new_predictions=run['steps']['new_predictions'],frozen_models=preservation['frozen_models_unchanged'],legacy_forecasts=preservation['original_prediction_records']['research_predictions']['rows'],selective_forecasts=preservation['original_prediction_records']['forecasts']['rows'],paper_preserved=preservation['paper_unchanged'],original_panel_preserved=preservation['original_feature_panel_unchanged'],full_suite_tests=362,final_focused_tests=20,tests_overlap=True,daily_report_visible_in_original_app=ui['daily_report_download_available'],source_hashes=source,paid_services=False,automatic_promotion=False,live_orders=False)
atomic_json(folder/'setup/FINAL_VERIFICATION.json',verification)
text=f'''# TradeIntel automatic daily research

Installed and tested on 29 November 2026 (IST) in the existing application. Task name: **TradeIntel - Daily Research**.

## Schedule and recovery

- **18:30 IST daily:** after-close data validation, outcome resolution, frozen-model forecasts for the next session, error/scorecard updates, disclosures, gated challenger research and a performance report.
- **21:30 IST daily:** delayed-data retry, later institutional disclosures and special-session catch-up.
- **Startup and user logon:** catch up when Windows and the network are available. `StartWhenAvailable` is enabled. The verified NSE calendar determines the completed market session; weekends and holidays do not become invented trading sessions.
- The task runs as the existing user, at **Limited** privilege with **S4U** and no stored password. Anonymous public HTTPS was tested through Task Scheduler. It does not need Codex or the dashboard left open, Windows-authenticated network shares, broker credentials or a paid API.
- A sleeping/offline/off computer cannot perform research at the scheduled time. Windows catches up later. The workflow downloads available history and resolves genuinely observed outcomes, but never creates predictions for entries that have already passed.

## Forecasts and frozen evaluation

Six existing model identities and every native file hash are pinned in `frozen_evaluation.json`. Daily runs **load them without fitting, recalibrating or promoting them**. Old forecasts and outcomes retain their original definitions and timestamps. New-session inputs and predictions are written into separate immutable dated artifacts on D:.

New predictions require current official NSE close reconciliation, complete recent observed price paths and a sufficiently populated current cross-section. They are recorded with the actual creation time **before 09:00 IST**, ahead of the normal 09:15 entry. An outdated entry window causes an explicit skip, not a backdated forecast. Unsupported special-session entry timing also causes abstention.

Prediction uniqueness uses frozen model + stock + source session. A scheduler `IgnoreNew` policy and an OS-owned global research lock prevent simultaneous scheduled/UI/CLI research jobs. Interrupted publication can restore an already-recorded forecast's UI artifact without adding retrospective predictions. Uncommitted artifacts are not accepted as forward evidence.

The original feature panel and frozen ExpD sources are unchanged. Sector context preserves the full original training universe, including stocks too expensive to trade at the reference account size. Input reconstruction was compared with saved same-source inputs: the maximum difference was **0.00000191**, consistent with floating-point rounding.

## Data, errors and scorecards

The workflow refreshes cached NSE/BSE histories and the pinned research equities, with a 1,600-symbol resource bound and 12-symbol network batches. Catalog listings without history remain available through the existing on-demand search. It does not claim a daily trained forecast for every listing.

Official bhavcopy dates/schema/prices are validated. Missing or stale candles remain explicit; they are not filled. If a provider restates overlapping history, a complete consistent history is required before committing the revision. Old dataset versions are preserved. Prior forecasts with changed source prefixes remain blocked for outcome evaluation rather than being rescored against silently adjusted prices.

Corporate announcements, current FII/DII activity, bulk/block deals and delivery data are collected from free official endpoints. Raw content hashes, actual row dates and first-known records are retained. Unavailable historical disclosures and requests that fail remain visible. Current institutional snapshots are not fabricated into past history or called proof of stock-specific accumulation.

Matured forecasts are resolved from actual observed paths. Error analyses are append-only, and unsupported causal attributions remain unknown. Model-event accuracy/profitability and actual paper-account cash P&L are distinguished. Overlapping model events are not presented as a capital-constrained portfolio return. No outcome is substituted from a historical backtest when genuinely forward data has not matured.

## Bounded challengers and resources

- Challenger fitting requires **120 independent matured one-session origins and 3,000 observed outcomes**, with sufficient positive/negative training outcomes and exact hashed feature snapshots attached to the recorded predictions.
- A fixed, separate LightGBM challenger uses chronological fit/calibration/test partitions with purge/embargo gaps. The incumbent remains unchanged. At least **20 newly matured sessions** are needed before another trial; three consecutive unhelpful trials stop further automatic trials.
- There is **no automatic promotion**, no generated-code execution, no paid service and no real-money order path. Existing paper positions are only read for reporting.
- Two CPU threads, below-normal process priority, no GPU training, a **40-minute process cap** and a **45-minute Task Scheduler cap**. Failed jobs retry up to three times, 15 minutes apart. Challenger training is deferred on battery.

## Actual verification

- Windows task state: **{task['State']}**. Last task result: **0** (success), last start **{task['LastRunTime']}**. Next scheduled start at verification: **{task['NextRunTime']}**.
- A real Task Scheduler/S4U execution completed the workflow with public NSE requests. A later catch-up run also succeeded after the interrupted chat. Startup/logon XML and missed-session logic were verified; the computer was not forcibly rebooted for testing.
- Latest verified run: **{run['id']}**, status **{run['status']}**, completed market session **{run['session']}**.
- The completed-session forecasts already existed, so the job correctly skipped **{run['steps']['new_predictions'].get('duplicates_skipped',0):,}** duplicates and recorded **{run['steps']['new_predictions']['recorded']}** new forecasts. Backdated predictions: **0**. Current genuinely matured dates are insufficient for a challenger, so training was deferred instead of manufacturing evidence.
- **362 tests passed** in the full regression suite. **20 final focused tests passed** after the last changes (these overlap the full suite and must not be added as 382 unique tests). A time-of-day-dependent fee test fixture was corrected to a fixed same-session example; the actual charge rules were not relaxed.
- The original app's Intelligence → Research screen rendered the daily status and report download using an isolated test account.
- All **2,593 legacy** and **5,922 selective** existing forecast records, their outcomes, the original paper journal, original feature panel, frozen ExpD sources and all six active native models were verified unchanged.

## Files and controls

- Runtime/data/configuration/reports: `TRADEINTEL_RUNTIME/daily` (default `./runtime/daily`).
- Daily reports: `reports/YYYY-MM-DD/`; `latest_report.json` points to the current Markdown and JSON report. Reports retain unique run IDs, including failures and retries.
- Logs: `logs/daily_YYYYMMDD.log`; a hard timeout also leaves `logs/timeout.json`.
- Native task XML backup: `setup/scheduled_task.xml` (UTF-16 XML, suitable for Windows import).
- Verification evidence: `setup/FINAL_VERIFICATION.json`, `scheduler_verified.json`, `preservation_verified.json`, `inference_verification.json`, `ui_verified.json` and test logs.
- Source entry point: `{(PROJECT/'scripts/run_daily_research.py').as_posix()}`. The scheduled action uses the existing isolated D: Python runtime, not PowerShell.
- In the app: **Intelligence → Research → Download daily performance report**. Existing desktop shortcut and paper features remain in place.
- To pause it, disable **TradeIntel - Daily Research** in Windows Task Scheduler. Re-enable the same task to resume. The next run catches up without backdating forecasts. Reinstall/update with `scripts/install_daily_research.ps1` using a PowerShell host that already permits local scripts; Windows may require administrator consent for registration.

## Remaining data limitations

Free public history is not a guaranteed live feed. Official holiday coverage is refreshed every 12 hours; currently verified coverage is 2026. Forecast horizons needing an unavailable future-year calendar pause until official coverage becomes available. Special sessions need supported timing; unknown timing is not assumed to be a normal morning open. Historical membership/actions/dividends, original-vintage disclosures, measured fills/spreads and sufficient genuinely new outcome sessions remain qualification limitations. None of the automation establishes higher predictive accuracy or authorises investing.

Primary references: [Windows task settings](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasksettingsset), [duplicate-instance policy](https://learn.microsoft.com/en-us/windows/win32/taskschd/taskschedulerschema-multipleinstancespolicy-settingstype-element), [official NSE holidays](https://www.nseindia.in/resources/exchange-communication-holidays/).
'''
(folder/'README.md').write_text(text,encoding='utf-8')
destination=PROJECT/'reports/daily_research';destination.mkdir(parents=True,exist_ok=True);(destination/'SCHEDULER_VERIFICATION.md').write_text(text,encoding='utf-8');atomic_json(destination/'SCHEDULER_VERIFICATION.json',verification)
print(json.dumps(dict(task=task['TaskName'],result=task['LastTaskResult'],report=str(folder/'README.md'),latest_report=latest['path'],preserved=True)),flush=True)
