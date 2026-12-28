# Prediction intelligence recovery

The matched confidence diagnostic is isolated research code. Development and production models, predictions, outcomes, and scheduler settings are external inputs and remain untouched.

The original run used the workspace under `work/prediction_recovery` and the existing D: runtime. `audit.py` replays frozen inference and reads saved comparisons. `verify_lineage.py` checks source receipts and gates. Both enforce the time budget registered for this run. An authorized later diagnostic needs a new recorded run window and current source receipts.
