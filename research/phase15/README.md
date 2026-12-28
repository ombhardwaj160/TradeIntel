# Phase 15 research-only model collaboration

Run the isolated scripts from the original Codex workspace's `work/phase15` directory
with the Phase 11 and Phase 14 receipts, existing D: Python environment, and
approved historical panel. The recorded execution deadline applies to the
Phase 15 run. A later run needs its own documented time window and protocol.

`inputs.py` validates the sealed inputs and creates a frozen inference checkpoint.
`evaluate.py` reads that checkpoint and produces retrospective metrics and a
native no-trade comparison. `verify_phase15.py` checks the outputs, policy
pins and read-only operational receipt. No module is imported by production.
