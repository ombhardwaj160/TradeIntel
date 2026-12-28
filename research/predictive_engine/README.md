# TradeIntel predictive engine research

This folder implements the 8 December 2026 exploratory NSE EQ study. It uses the existing TradeIntel feature panel and shared-cash replay. It has no scheduler or order entry point.

`PREDICTIVE_ENGINE_RESULTS.md` records the results. The corrected study run and larger files are stored under `<RUNTIME_DIR>\phase10\lab_a\predictive_engine_20261208_calendar_corrected`. The model bundle includes its fit-only preprocessing, fixed direction rule, and optional price-bar profitability estimators. Machine-readable returns are decimal fractions. Load only the trusted local bundle from this run.

## Reproduce the 512-row inference check

Use the existing challenger Python environment with the TradeIntel checkout on `PYTHONPATH`. Pass the run directory containing `model_bundle.joblib` and `development_selection.json`. The inference input contains origin-only features. A zero or missing price is ineligible for economics and label columns are never loaded by the inference CLI.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$tiPython = '<PYTHON_ENV>\Scripts\python.exe'
$tiRun = '<RUNTIME_DIR>\phase10\lab_a\predictive_engine_20261208_calendar_corrected'
& $tiPython -B research/predictive_engine/infer.py --model-dir $tiRun --features "$tiRun\reload_input.parquet" --output work_predictions.parquet
& $tiPython -B research/predictive_engine/verify_run.py --run $tiRun --out research_verification.json
```

## Reproduce a separately authorized run

Use a new isolated D: research folder. The existing experiment locks at first fit. Supply the path to the prior TradeIntel archive-receipt folder and a single UTC deadline within the 90-minute budget to the preparation and fitting commands.

1. Run `preservation.py before --runtime <runtime> --app <checkout> --prior <prior> --out <new-run>` to pin frozen artifacts and forecasts.
2. Run `prepare.py --prior <prior> --out <new-run> --deadline <UTC-deadline>`. It verifies and reuses the five archive pins.
3. Run `run.py --prior <prior> --out <new-run> --deadline <UTC-deadline>`. It seals the experiment and logs each fit before execution. After an interrupted final evaluation, `--resume-score` requires matching source, dataset, and artifact pins and uses the frozen selection checkpoint without refitting.
4. Run `preservation.py after` with the same paths, then `verify_run.py` and the focused regressions.

The prior receipt folder for this run is stored outside Git under `<ARCHIVE_DIR>\work`. The dataset manifest records its archive receipt paths and hashes. The historical dataset excludes labels from the earlier applicable quarantine boundary onward. The benchmark helper separately accepts only official observations available at its supplied cutoff.

