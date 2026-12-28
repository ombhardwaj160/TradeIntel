"""Verify sealed artifacts, candidate export, dates, risk and fit budget."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from candidates import validate
from dataset import digest, read, write_json
from op_data import KEY
from op_models import monotonic_probs


def verify(root, other, source):
    plan = read(root/"experiment_manifest.json")
    data = read(root/"dataset_manifest.json")
    model = read(root/"development.json")
    result = read(root/"evaluation.json")
    correction_file = root/"export_recovery.json"
    correction = read(correction_file) if correction_file.exists() else {}
    if correction:
        assert correction["sealed_manifest_sha256"] == digest(root/"experiment_manifest.json")
    for name, sha in plan["source_sha256"].items():
        fix = correction.get("changes", {}).get(name)
        assert sha == (fix["before"] if fix else digest(source/name))
        if fix:
            assert fix["after"] == digest(source/name)
    assert data["panel_sha256"] == plan["panel_sha256"] == digest(root/"opportunity_panel.parquet")
    assert model["artifact_sha256"] == digest(root/"model_bundle.joblib")
    for name, sha in result["hashes"].items():
        assert digest(root/name) == sha
    history = pd.read_parquet(root/"historical_scores.parquet")
    assert not history.duplicated([*KEY,"policy"]).any()
    assert (history.session < history.entry_session).all()
    assert history.planned_end.max() < plan["protected_cutoff"]
    assert (history.planned_end >= history.entry_session).all()
    np.testing.assert_allclose(history[["p_target","p_stop","p_expiry"]].sum(axis=1),1.,rtol=0,atol=1e-8)
    assert history[["p_target","p_stop","p_expiry"]].ge(0).all().all()
    raw = pq.ParquetFile(root/"opportunity_panel.parquet").metadata
    assert raw.num_rows == data["rows"]
    label_col = raw.schema.names.index("planned_end")
    for i in range(raw.num_row_groups):
        assert raw.row_group(i).column(label_col).statistics.max < plan["protected_cutoff"]
    entries = [json.loads(line) for line in (root/"fit_attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [r for r in entries if r["status"]=="attempt"]
    ends = [r for r in entries if r["status"]!="attempt"]
    assert [x["attempt"] for x in starts]==[x["attempt"] for x in ends]==list(range(1,len(starts)+1))
    assert model["attempts"]==len(starts)<=plan["fit_budget"]
    assert model["sealed_before_final"] and not correction.get("fitting_repeated") and not correction.get("selection_changed")
    for receipt in result["replay"].values():
        if receipt["cash_reconciled"]:
            assert abs(receipt["gross"]-receipt["fees"]-receipt["net"]) <= 1e-8
            assert abs(receipt["closing_cash"]+receipt["unsettled"]-1000-receipt["net"]) <= 1e-8
        assert receipt["observed_fills"] == 0 and receipt["max_planned_risk"] <= 10.00000001
    for entry in result["coverage"]:
        v = entry["model"]
        assert v["resolved"] <= v["issued"] <= entry["total_origin_keys"]
    candidates = read(root/"candidates.json")
    for row in candidates:
        validate(row)
    assert len(candidates) == len(pd.read_csv(root/"candidates.csv")) == result["exact_reload"]
    assert candidates == read(other/"candidates.json")
    features = pd.read_parquet(root/"candidate_features.parquet")
    model_bundle = joblib.load(root/"model_bundle.joblib")
    prob = monotonic_probs(features, model_bundle["estimator"], model_bundle["preprocessing"],
                           model_bundle["temperature"])
    barrier_pair = features[[*KEY,"policy"]].assign(hit=prob[:,0])
    barrier_pair = barrier_pair.loc[barrier_pair.policy.isin(["h10_5_3", "h10_8_3"])].pivot(
        index=KEY, columns="policy", values="hit").dropna()
    assert len(barrier_pair) > 0 and barrier_pair.h10_8_3.le(barrier_pair.h10_5_3 + 1e-12).all()
    protected = read(root/"protected_verification.json")
    assert protected["files_unchanged"] and protected["scheduler_xml_unchanged"] and protected["scheduler_enabled"]
    assert all(protected[k]["existing"] == protected[k]["unchanged"] for k in ("directions","profit"))
    return dict(panel_rows=raw.num_rows, opportunity_score_rows=len(history), maximum_label_end=history.planned_end.max(),
                verified_fit_attempts=len(starts), failed_attempts=sum(r["status"]=="failed" for r in ends),
                exact_cli_rows=len(candidates), source_lock_verified=True, probability_coherence_verified=True,
                monotonic_barrier_pairs=len(barrier_pair),
                protected_shadow_rows=protected["directions"]["unchanged"],
                protected_profit_rows=protected["profit"]["unchanged"], scheduler_xml_unchanged=True,
                reconciled_scenarios=sum(r["cash_reconciled"] for r in result["replay"].values()))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--fresh-output",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    proof=verify(args.run,args.fresh_output,Path(__file__).resolve().parent)
    write_json(args.out,proof)
    print(proof)

