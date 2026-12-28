"""Freeze, train and evaluate one capped opportunity experiment."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"


def configure(deadline):
    import psutil
    from src.intelligence.research_job_guard import ResearchJob
    remaining = (deadline-datetime.now(timezone.utc)).total_seconds()
    if not 0 < remaining <= 5400:
        raise TimeoutError("Research deadline outside the 90-minute cap or expired")
    p = psutil.Process()
    p.cpu_affinity(p.cpu_affinity()[:2])
    guard = ResearchJob(2**32)
    timer = threading.Timer(remaining, os._exit, [124])
    timer.daemon = True
    timer.start()
    return guard, timer


def sample(root, dates, plan):
    import pandas as pd
    import pyarrow.parquet as pq
    file = pq.ParquetFile(root / "opportunity_panel.parquet")
    slots = set(dates)
    chosen = []
    for i in range(file.num_row_groups):
        stamp = file.metadata.row_group(i).column(0).statistics
        if stamp is None or stamp.min not in slots:
            continue
        data = file.read_row_group(i).to_pandas()
        first = data.loc[data.policy.eq(plan["policies"][0]["id"]), ["isin","symbol"]].copy()
        first["tie"] = pd.util.hash_pandas_object(first, index=False).to_numpy()
        first = first.nsmallest(plan["sample_stock_origins_per_date"], "tie").drop(columns="tie")
        chosen.append(data.merge(first, on=["isin","symbol"], how="inner", validate="many_to_one"))
    if not chosen:
        raise ValueError("Empty training sample")
    return pd.concat(chosen, ignore_index=True)


def quotes(meta, start, stop):
    import pandas as pd
    from src.intelligence.phase10_stock import ACTION_BOUNDARIES
    names = ["day","isin","symbol","official_previous_close","open","high","low","close","volume"]
    frames = []
    for source in meta["sources"]:
        frames.append(pd.read_parquet(source["path"], columns=names+["exchange","series","price_basis"],
                                     filters=[("day",">=",start), ("day","<=",stop)]))
    data = pd.concat(frames,ignore_index=True)
    data = data.loc[data.exchange.eq("NSE") & data.series.eq("EQ") & data.price_basis.eq("as_traded")]
    duplicates = data.duplicated(["day","isin"], keep=False)
    return {row[:3]: row[3:] for row in data.loc[~duplicates,names].itertuples(index=False,name=None)
            if row[0] not in ACTION_BOUNDARIES.get(row[1], ())}


def main(args):
    job, timer = configure(args.deadline)
    began = time.monotonic()
    import joblib
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from threadpoolctl import threadpool_limits
    from candidates import REQUIRED, persist, plans
    from dataset import digest, read, write_json
    from evaluate import block_intervals
    from fit_models import FitLedger
    from op_data import KEY, allowed_days, partition
    from op_eval import assign, choose_policy, prepare_eval, research_metrics
    from op_models import fit, monotonic_probs
    from op_replay import replay

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    source = Path(__file__).resolve().parent
    root = args.out
    manifest_file = root / "experiment_manifest.json"
    metadata_file = root / "development.json"
    model_file = root / "model_bundle.joblib"
    plan = read(source/"protocol.json")
    evidence = read(root/"dataset_manifest.json")
    data_pin = digest(root/"opportunity_panel.parquet")
    if data_pin != evidence["panel_sha256"] or not (root/"protected_before.json").exists():
        raise ValueError("Dataset or read-only preservation baseline failed")
    regular = evidence["regular"]
    h = max(p["horizon"] for p in plan["policies"])
    windows = {k: allowed_days(regular,v,h,plan["embargo_regular_sessions"]) for k,v in plan["windows"].items()}
    paths = {name: digest(source/name) for name in ("barriers.py","op_data.py","op_eval.py","op_models.py",
                                                   "op_replay.py","candidates.py","op_run.py","protocol.json")}
    cap = min(plan["fit_budget"], 32)
    if sum(plan["allocation"].values()) > cap:
        raise ValueError("Fit allocation exceeds the budget")
    with threadpool_limits(limits=2):
        if not args.resume_score:
            if manifest_file.exists():
                raise FileExistsError("Sealed experiment already started. No repeated fitting.")
            write_json(manifest_file, plan | dict(sealed_at=datetime.now(timezone.utc).isoformat(),
                deadline=args.deadline.isoformat(), panel_sha256=data_pin, protected_cutoff=plan["cutoff"],
                provenance={str(path):digest(path) for path in [
                    args.app/"research_policy.json", args.app/"phase4_policy.json", args.app/"src/intelligence/p8_portfolio.py",
                    args.app/"src/intelligence/p7_reward.py", args.app/"research/predictive_engine/dataset.py",
                    args.app/"research/predictive_engine/evaluate.py"]},
                source_sha256=paths, date_windows={name:dict(first=days[0],last=days[-1],slots=len(days))
                                                   for name,days in windows.items()}))
            ledger = FitLedger(root, cap, args.deadline)
            train, early, oof = (sample(root, windows[name], plan) for name in ("train","oof_fit","oof_score"))
            cal = partition(root, windows["calibration"])
            dev = partition(root, windows["selection"])
            print("Training samples",len(train),len(early),len(oof),"calibration",len(cal),"selection",len(dev),flush=True)
            model, selection, prob, review = fit(train, early, oof, cal, dev, plan, ledger)
            best, rates = choose_policy(selection, prob, model, windows["selection"], plan)
            model["policy"] = best
            alternate = model_file.with_suffix(".partial")
            joblib.dump(model, alternate, compress=3)
            alternate.replace(model_file)
            write_json(metadata_file, review | dict(policy=best, selection=rates, attempts=ledger.attempted,
                artifact_sha256=digest(model_file), sealed_before_final=True, fit_seconds=time.monotonic()-began,
                job=job.status(), final_predictions_reopened=False))
            print("Frozen development choice",best,model["name"],"registered fits",ledger.attempted,flush=True)
            del train, early, oof, cal, dev, selection, prob
        else:
            lock = read(manifest_file)
            expected = lock["source_sha256"].copy()
            if args.export_fix is not None:
                repair = read(args.export_fix)
                if (digest(manifest_file) != repair["sealed_manifest_sha256"]
                        or set(repair["changes"]) != {"candidates.py","op_run.py"}
                        or any(expected[name] != transition["before"] for name, transition in repair["changes"].items())):
                    raise ValueError("Scoring recovery receipt differs from the sealed code")
                expected.update({name: transition["after"] for name, transition in repair["changes"].items()})
            if expected != paths or lock["panel_sha256"] != data_pin:
                raise ValueError("Scoring resume differs from the sealed experiment")

        checkpoint = read(metadata_file)
        if digest(model_file) != checkpoint["artifact_sha256"] or (root/"evaluation.json").exists():
            raise FileExistsError("Missing/changed bundle or a completed final scoring receipt")
        model = joblib.load(model_file)
        dates = windows["exploratory_final"]
        final = partition(root, dates)
        if final.planned_end.max() >= plan["cutoff"]:
            raise ValueError("Protected label accidentally admitted")
        probabilities = monotonic_probs(final, model["estimator"], model["preprocessing"], model["temperature"])
        scored = prepare_eval(assign(final, probabilities, model))
        del probabilities
        main_rows = scored.loc[scored.policy.eq(checkpoint["policy"])].copy()
        result = research_metrics(main_rows, scored, plan, dates)
        fixed = scored.loc[scored.policy.eq("h5_3_2")]
        atr = scored.loc[scored.policy.eq("h5_atr")]
        common = main_rows.loc[main_rows.admitted & ~main_rows.crosses_special, KEY].merge(
            fixed.loc[fixed.admitted & ~fixed.crosses_special, KEY], on=KEY, validate="one_to_one").merge(
            atr.loc[atr.admitted & ~atr.crosses_special, KEY], on=KEY, validate="one_to_one")
        primary = main_rows.merge(common,on=KEY,validate="one_to_one")
        fixed = fixed.merge(common,on=KEY,validate="one_to_one")
        atr = atr.merge(common,on=KEY,validate="one_to_one")
        entry_day = scored.entry_session.min()
        last_day = scored.planned_end.max()
        observed = quotes(evidence, entry_day, last_day)
        economy, logs = replay(primary, fixed, atr, regular, observed, entry_day, last_day)
        write_json(root/"replay_receipts.json",logs)
        for record in economy.values():
            record["net_intervals_vs_no_trade"] = block_intervals(
                list(record["net_by_day"].values()), plan["seed"]) if record["cash_reconciled"] else {}
        candidate_day = main_rows.session.max()
        features = final.loc[final.session.eq(candidate_day), REQUIRED].copy()
        features.to_parquet(root/"candidate_features.parquet",index=False,compression="zstd")
        printed = plans(model, features, checkpoint["artifact_sha256"])
        from_file = plans(joblib.load(model_file), pd.read_parquet(root/"candidate_features.parquet"),
                          checkpoint["artifact_sha256"])
        if printed != from_file:
            raise ValueError("Reload did not exactly reproduce candidate scores")
        persist(printed, root)
        main_rows[[*KEY,"policy","entry_session","planned_end","event","event_day","p_target","p_stop","p_expiry",
                   "expected_net_pct","scenario_net","admitted","mfe","mae","terminal","conservative_return"]].to_parquet(
                   root/"historical_scores.parquet",index=False,compression="zstd")
        gates = plan["qualification"]
        primary_eval = next(x for x in result["coverage"] if x["coverage_target"]==.1)
        pick = primary_eval["model"]
        gain = primary_eval["difference"]
        horizon = next(spec["horizon"] for spec in plan["policies"] if spec["id"] == checkpoint["policy"])
        blocks = [str(b) for b in (5,10,20) if b >= horizon]
        gate_report = dict(resolved_coverage=(pick["resolved_coverage"] or 0) >= gates["coverage_min"],
            resolved_fraction=(pick["resolved_fraction"] or 0) >= gates["resolved_min"],
            independent_dates=pick["resolved_dates"] >= gates["min_dates"],
            target_precision=(pick["date_equal_precision"] or 0) >= gates["target_precision_min"],
            precision_gain=all((gain[k]["paired_precision"] or 0) >= gates["gain_min"] for k in ("price_volume","atr_rank")),
            positive_adjusted_precision_and_net=all((gain[k][name][b]["adjusted_lower"] or 0)>0
                for k in ("price_volume","atr_rank") for name in ("precision_intervals","scenario_net_intervals") for b in blocks),
            positive_cash_cohort=economy["model_base"]["cash_reconciled"] and economy["model_base"]["net"]>0,
            prospective_confirmation=False)
        result.update(replay=economy, economic_common_keys=len(common), example_origin=candidate_day,
                      exact_reload=len(printed), historical_dates=[dates[0],dates[-1]],
                      gate_report=gate_report, qualified=all(gate_report.values()),
                      runtime=job.status()|dict(elapsed_seconds=time.monotonic()-began),
                      hashes={name:digest(root/name) for name in ("historical_scores.parquet","replay_receipts.json",
                          "candidates.json","candidate_features.parquet","development.json","experiment_manifest.json")})
        write_json(root/"evaluation.json", result)
        print("Historical evaluation",len(dates),"slots", "policy", checkpoint["policy"], "qualified",result["qualified"],flush=True)
    timer.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--deadline",required=True,type=datetime.fromisoformat)
    parser.add_argument("--resume-score",action="store_true")
    parser.add_argument("--export-fix",type=Path,help="Allow only a documented candidate export and resume-verifier change")
    main(parser.parse_args())

