# TradeIntel opportunity engine research

The package builds and evaluates long-only NSE EQ entry, barrier, and expiry scenarios. It uses the corrected historical TradeIntel panel and sealed archive receipts. The candidate CLI reads origin features and exports illustrative plans or abstentions.

## Reproduce the candidate output

From the TradeIntel checkout in PowerShell, use the installed challenger interpreter and existing research utilities.

```powershell
$tradeIntel = (Get-Location).Path
$env:PYTHONPATH = "$tradeIntel\research\predictive_engine;$tradeIntel"
$tiPython = '<PYTHON_ENV>\Scripts\python.exe'
$tiOpportunity = '<RUNTIME_DIR>\phase10\lab_a\opportunity_engine_20261209'
& $tiPython -B research/opportunity_engine/candidates.py --run $tiOpportunity --features "$tiOpportunity\candidate_features.parquet" --destination opportunity_example
```

The example contains model outputs from a reused historical date. It uses an assumed origin decision clock and indicative fallback tick. Feed all registered variants for an origin to the CLI so it can enforce the constraint across the two comparable fixed barriers. The JSON and CSV include candidate status and reason codes.

The standalone candidate view can be regenerated with `candidate_view.py --candidates <candidates.json> --out <view.html>`. It filters and sorts the sealed export locally.

## Reproduce a separately authorized run

1. Create a fresh isolated D: research directory. Run the earlier predictive engine's `preservation.py before` with runtime, application checkout, prior receipts, and research output paths.
2. Run `prepare_op.py --out <research-folder> --previous-run <corrected-predictive-run> --prior-receipts <prior-receipts-folder> --deadline <utc-deadline>`.
3. Run `op_run.py --app <checkout> --out <research-folder> --deadline <utc-deadline>`. The fit ledger prevents a repeat after the experiment seals. A technical export failure can resume with `--resume-score` and the exact source amendment receipt.
4. Run `preservation.py after`, the standalone candidate CLI, and `verify_op.py` using both copies of the candidate output.

The corrected predictive run is stored under `<RUNTIME_DIR>\phase10\lab_a\predictive_engine_20261208_calendar_corrected`, with archive receipts stored outside Git in `<ARCHIVE_DIR>\work`. The larger panel and historical score Parquet stay out of Git.

