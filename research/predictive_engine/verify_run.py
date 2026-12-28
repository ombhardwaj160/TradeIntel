"""Independently verify run artifacts and summarize feature coverage and shift."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dataset import digest, read, write_json
from engine import KEY, MARKET, STOCK, chronological_mask


def distribution(panel, plan, manifest, label):
    start, stop = plan["windows"][label]
    fields = [*STOCK, *MARKET]
    data = pq.read_table(panel, columns=["session", "label_end", "target", "sector_missing", *fields],
                         filters=[("session", ">=", start), ("session", "<", stop)]).to_pandas()
    mask = chronological_mask(data.session, data.label_end, manifest["source_slate"], start, stop,
                              plan["embargo_sessions"])
    data = data.loc[mask]
    summary = {}
    for name in fields:
        values = data[name].dropna()
        summary[name] = dict(missing=int(data[name].isna().sum()),
                             p05_p50_p95=values.quantile([.05, .5, .95]).tolist())
    return dict(rows=len(data), labels=int(data.target.notna().sum()), dates=data.session.nunique(),
                per_date_stock_counts=data.groupby("session").size().quantile([.05, .5, .95]).tolist(),
                sector_missing=int(data.sector_missing.sum()), features=summary)


def verify(run):
    locks = read(run / "experiment_manifest.json")
    records = [json.loads(row) for row in (run / "fit_attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    attempts = [r for r in records if r["status"] == "attempt"]
    done = [r for r in records if r["status"] in ("fitted", "failed")]
    assert [r["attempt"] for r in attempts] == list(range(1, len(attempts)+1))
    assert [r["attempt"] for r in done] == [r["attempt"] for r in attempts]
    assert len(attempts) == len({r["name"] for r in attempts}) <= 32
    assert locks.get("previous_fit_attempts", 0) + len(attempts) <= 32
    final = read(run / "evaluation.json")
    selection = read(run / "development_selection.json")
    assert selection["frozen_before_final"] and selection["fit_attempts"] == len(attempts)
    expected = final["hashes"]
    for item, name in (("panel", "panel.parquet"), ("model_bundle", "model_bundle.joblib"),
                       ("historical_predictions", "historical_predictions.parquet"),
                       ("paper_simulation_receipt", "paper_simulation_receipt.json"),
                       ("experiment_manifest", "experiment_manifest.json"),
                       ("development_selection", "development_selection.json")):
        assert digest(run / name) == expected[item], name
    assert locks["dataset_sha256"] == expected["panel"]
    assert selection["bundle_sha256"] == expected["model_bundle"]
    panel = run / "panel.parquet"
    manifest = read(run / "dataset_manifest.json")
    data = pd.read_parquet(panel, columns=[*KEY, "label_end"])
    assert not data.duplicated(KEY).any()
    assert data.session.lt(data.label_end).all() and data.label_end.max() < "2023-02-28"
    assert manifest["rows"] == len(data)
    history = pd.read_parquet(run / "historical_predictions.parquet", columns=[*KEY, "label_end", "eligible", "p", "decision"])
    assert not history.duplicated(KEY).any()
    assert history.p.between(0, 1).all() and history.decision.eq("ABSTAIN").eq(~history.eligible).all()
    assert set(history.session) <= set(data.session)
    for row in final["selective_curve"]:
        assert 0 <= row["scored"] <= row["issued"] <= row["eligible_universe"]
        assert set(r["rows"] for r in row["controls"].values()) == {row["scored"]}
        assert sum(row["confusion"].values()) == row["scored"]
    for row in final["economics"]["strategies"].values():
        assert np.isclose(row["gross_inr"] - row["costs_inr"], row["net_inr"])
        assert np.isclose(row["closing_cash"] + row["unsettled_proceeds"], 1000 + row["net_inr"])
        assert row["largest_entry_inr"] <= 200 and row["largest_reserved_stop_risk_inr"] <= 10
    return dict(panel_rows=len(data), panel_label_end=data.label_end.max(), panel_keys_unique=True,
                evaluated_predictions=len(history), exact_bundle_hashes_checked=True, per_strategy_cash_reconciled=True,
                attempted=len(attempts), previous_attempts=locks.get("previous_fit_attempts", 0),
                fitted=sum(r["status"] == "fitted" for r in done),
                failed=[r for r in done if r["status"] == "failed"],
                distribution={window: distribution(panel, locks, manifest, window)
                              for window in ("train", "final_exploratory")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proof = verify(args.run)
    write_json(args.out, proof)
    print({k: v for k, v in proof.items() if k != "distribution"})


if __name__ == "__main__":
    main()

